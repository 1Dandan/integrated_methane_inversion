#!/bin/bash

# One-time move of the target face directories to this cluster's paths,
# after they were converted with convert_rundirs.sh on a cluster that used
# other paths (Lizzie's: /home/ec2-user/fsx/..., and the IMI cloned in
# /home/ec2-user/integrated_methane_inversion). Run it after the IMI is
# checked out at imi_dir and test_dir is on FSx.
#
# Usage:
#   ./relocate_rundirs.sh            # dry run: print what would change
#   ./relocate_rundirs.sh --apply    # make the changes
#
# Works on every folder in test_dir (the 220 faces, the C360 run, logs...)
# and on the face configs in imi_dir/config_dir. It:
#   1. Stops if a job is in the Slurm queue for a folder in test_dir
#   2. Points every link whose target starts with an old path (old_paths
#      below) at the new path (new_paths)
#   3. Replaces the old paths in small text files (under 1 MB). Skipped:
#      model output (OutputDir/, OverpassDiagnostics/), conversion_backup/,
#      logs (*.log, *.out, *.stderr, *.tmp), old run scripts (*.run.old)
#      and data files (*.nc, *.nc4, *.pkl, *.npy, *.npz, *.png)
#   4. Brings the face configs up to date with the base config
#      (template_config): in each face's own copy (<face>/config_<face>.yml)
#      and in imi_dir/config_dir, removes UseSpotRunScript (there is one run
#      script now) and sets the partitions (partition_keys) to the base
#      config's. Makes each config in imi_dir/config_dir that does not exist
#      yet from the face's own copy, and warns about keys of the base config
#      a face config lacks.
#   5. Replaces the copies of the old GCHP run script template in each face
#      (template_run/ and hemco_prior_emis/gchp_ch4_run.template) with the
#      IMI's, and deletes the old run scripts convert_rundirs.sh kept
#      (jacobian_runs/*/<run>.run.old; conversion_backup/ has them too). The
#      IMI copies template_run's template when it makes posterior or spinup
#      runs, and the old one must not be used on these runs: it would not
#      find the renamed restarts.
#   6. Reports old paths still left and links that point to nothing.
#      Links to GCHP executables point to nothing until GCHP is built in
#      imi_dir/GCHP/build/bin.
#
# Run scripts (<run>.run) are not changed: run_segments.sh replaces each with
# the run script template at the run's next submission.
#
# Run it again after changing partition_keys or the base config's partitions.
#
# Paths match only as a whole path or the start of one: an old path must be
# followed by /, a quote, whitespace or the end of the text. So
# .../dzhang-imi-gchp never matches .../dzhang-imi-gchp-output.
#
# Reading a file that is not on FSx yet loads it from S3. Step 3 reads the
# small files of every folder, read_parallel at a time.
#
# Can be rerun: what is already moved is left as it is.

set -e
shopt -s nullglob
cd "$(dirname "$0")"
source ./gchp_imi_common.sh

#--------------------------------------------------------------------------
# Old paths and their new paths, longest first
#--------------------------------------------------------------------------
input_dir=/fsx/input   # s3://dzhang-imi-gchp
old_paths=(
    /home/ec2-user/fsx/dzhang-imi-gchp-output/output
    /home/ec2-user/fsx/dzhang-imi-gchp
    /home/ec2-user/integrated_methane_inversion/gchp.env
    /home/ec2-user/integrated_methane_inversion
    /n/holylfs06/LABS/jacob_lab2/Lab/dzhang8/process-imi-aws/output
    /fsx_output/output
    /fsx_output/imi-gchp
    /fsx_input
)
new_paths=(
    "${test_dir}"
    "${input_dir}"
    "${env_file}"
    "${imi_dir}"
    "${test_dir}"
    "${test_dir}"
    "${imi_dir}"
    "${input_dir}"
)

# How many files to read at a time in step 3
read_parallel=32

# Keys of the face configs set to the base config's value in step 4
partition_keys="SchedulerPartition InvSchedulerPartition"

if [[ $# -eq 1 && "$1" == "--apply" ]]; then
    apply=true
elif [[ $# -eq 0 ]]; then
    apply=false
else
    echo "Usage: $0 [--apply]"
    exit 1
fi

# Function to test whether changes are being made (--apply) or not
applying() {
    [[ "${apply}" == true ]]
}

# Function to print a path with an old path at its start replaced by the
# new one, or the path unchanged
# Argument: path
map_path() {
    local p=$1
    local i old
    for i in "${!old_paths[@]}"; do
        old=${old_paths[i]}
        if [[ "${p}" == "${old}" || "${p}" == "${old}/"* ]]; then
            echo "${new_paths[i]}${p#${old}}"
            return
        fi
    done
    echo "${p}"
}

# Perl program replacing the old paths in text, a Perl regular expression
# matching any of them, and grep options for a quick first test
end_of_path="(?=[/\"'\\s]|\$)"
perl_prog=""
match_re=""
grep_args=()
for i in "${!old_paths[@]}"; do
    perl_prog+="s#\\Q${old_paths[i]}\\E${end_of_path}#${new_paths[i]}#g; "
    match_re+="${match_re:+|}$(sed 's/[.[\*^$()+?{|]/\\&/g' <<< "${old_paths[i]}")"
    grep_args+=( -e "${old_paths[i]}" )
done
match_re="(?:${match_re})${end_of_path}"

# Function to list (NUL-separated) the text files under the given folders
# that contain an old path
# Arguments: folders
files_with_old_paths() {
    find "$@" \( -name OutputDir -o -name OverpassDiagnostics -o -name conversion_backup \) -prune \
        -o -type f -size -1024k \
        ! -name '*.log' ! -name '*.out' ! -name '*.stderr' ! -name '*.tmp' ! -name '*.run.old' \
        ! -name '*.nc' ! -name '*.nc4' ! -name '*.pkl' ! -name '*.npy' ! -name '*.npz' ! -name '*.png' \
        -print0 \
        | { xargs -0 -P "${read_parallel}" -n 50 grep -lIF --null "${grep_args[@]}" || true; } \
        | RE="${match_re}" perl -0 -ne 'chomp; my $f = $_; open(my $h, "<", $f) or next;
              while (my $l = <$h>) { if ($l =~ /$ENV{RE}/) { print "$f\0"; last } }'
}

# Function to list (NUL-separated) the links under the given folders
# Arguments: folders
links_under() {
    find "$@" \( -name OutputDir -o -name conversion_backup \) -prune -o -type l -print0
}

if applying; then
    echo "Relocating the folders in ${test_dir}"
else
    echo "DRY RUN: showing what would change in ${test_dir}. Nothing is changed."
fi
echo "Path changes:"
for i in "${!old_paths[@]}"; do
    printf "  %-62s -> %s\n" "${old_paths[i]}" "${new_paths[i]}"
done

#--------------------------------------------------------------------------
# 1. Checks
#--------------------------------------------------------------------------
if ! command -v perl >/dev/null; then
    echo "ERROR: perl is needed but not found."
    exit 1
fi
if [[ ! -d "${test_dir}" ]]; then
    echo "ERROR: ${test_dir} does not exist."
    exit 1
fi
if ! active=$(active_run_dirs); then
    echo "ERROR: squeue failed, so it is unknown whether jobs are running. Nothing was changed."
    exit 1
fi
test_dir_phys=$(cd -P "${test_dir}" && pwd)
if grep -q "^${test_dir_phys}/" <<< "${active}"; then
    echo "ERROR: jobs in the Slurm queue use these folders. Cancel them (or stop run_segments.sh and wait) first:"
    grep "^${test_dir_phys}/" <<< "${active}" | sed 's/^/  /'
    exit 1
fi
if [[ ! -f "${env_file}" ]]; then
    echo "WARNING: ${env_file} does not exist yet. Links to it will point to nothing until it does."
fi

dirs=( "${test_dir}"/*/ )
dirs=( "${dirs[@]%/}" )
if [[ -d "${imi_dir}/${config_dir}" ]]; then
    dirs+=( "${imi_dir}/${config_dir}" )
fi
echo "Folders: ${#dirs[@]} (${dirs[0]##*/} ... ${dirs[${#dirs[@]}-1]##*/})"

#--------------------------------------------------------------------------
# 2. Links
#--------------------------------------------------------------------------
echo ""
echo "Links:"
num_links=0
while IFS= read -r -d '' link; do
    target=$(readlink "${link}")
    new_target=$(map_path "${target}")
    [[ "${new_target}" != "${target}" ]] || continue
    num_links=$((num_links + 1))
    if (( num_links <= 5 )); then
        echo "  ${link#${test_dir}/} -> ${new_target}"
    fi
    if applying; then
        ln -nsf "${new_target}" "${link}"
    fi
done < <(links_under "${dirs[@]}")
if (( num_links > 5 )); then
    echo "  ... and $((num_links - 5)) more"
fi
echo "  ${num_links} link(s) to change"

#--------------------------------------------------------------------------
# 3. Paths in text files
#--------------------------------------------------------------------------
echo ""
echo "Text files (reading small files, ${read_parallel} at a time; files not on FSx yet are loaded from S3)..."
start_time=$(date +%s)
num_files=0
while IFS= read -r -d '' file; do
    num_files=$((num_files + 1))
    if (( num_files <= 5 )); then
        echo "  ${file#${test_dir}/}"
        if ! applying; then
            perl -ne "chomp; \$o=\$_; ${perl_prog} print \"      \$o\n   -> \$_\n\" if \$_ ne \$o" "${file}" | head -n 4
        fi
    fi
    if applying; then
        perl -pi -e "${perl_prog}" "${file}"
    fi
done < <(files_with_old_paths "${dirs[@]}")
if (( num_files > 5 )); then
    echo "  ... and $((num_files - 5)) more"
fi
echo "  ${num_files} file(s) to change ($(( $(date +%s) - start_time )) s)"

#--------------------------------------------------------------------------
# 4. Face configs
#--------------------------------------------------------------------------

# Function to print what update_config would change in a config, one item
# per line, or nothing
# Argument: config
config_changes() {
    local key value
    if grep -q "^UseSpotRunScript:" "$1"; then
        echo "remove UseSpotRunScript"
    fi
    for key in ${partition_keys}; do
        value=$(grep "^${key}:" "${template_config}" | head -n 1 | cut -d: -f2- | sed 's/^ *//')
        if [[ "$(grep "^${key}:" "$1" | head -n 1 | cut -d: -f2- | sed 's/^ *//')" != "${value}" ]]; then
            echo "${key}: ${value}"
        fi
    done
}

# Function to remove UseSpotRunScript from a config and set its partitions
# to the base config's
# Argument: config
update_config() {
    local key value tmp
    tmp=$(mktemp)
    grep -v "^UseSpotRunScript:" "$1" > "${tmp}" || true
    cat "${tmp}" > "$1"
    rm -f "${tmp}"
    for key in ${partition_keys}; do
        value=$(grep "^${key}:" "${template_config}" | head -n 1 | cut -d: -f2- | sed 's/^ *//')
        set_config "$1" "${key}" "${value}"
    done
}

# Function to warn about keys of the base config that a config lacks
# Argument: config
check_keys() {
    local missing
    missing=$(comm -23 <(grep -oE '^[A-Za-z0-9_]+:' "${template_config}" | sort -u) \
                       <(grep -oE '^[A-Za-z0-9_]+:' "$1" | sort -u) | tr -d ':' | tr '\n' ' ')
    if [[ -n "${missing}" ]]; then
        echo "  WARNING: $1 lacks keys of the base config: ${missing}"
    fi
}

echo ""
echo "Face configs (base config: ${template_config}):"
end_face=$(( start_face + num_faces - 1 ))
num_made=0
num_updated=0
for ((i_face=start_face; i_face<=end_face; i_face++)); do
    face_name=$(face_name_for ${i_face})
    config="${imi_dir}/$(config_for "${face_name}")"
    saved="${test_dir}/${face_name}/config_${face_name}.yml"
    if [[ ! -f "${saved}" ]]; then
        echo "  WARNING: ${saved} does not exist"
        continue
    fi
    for key in StartDate EndDate; do
        if [[ "$(grep "^${key}:" "${saved}")" != "$(grep "^${key}:" "${template_config}")" ]]; then
            echo "  WARNING: ${key} in ${saved} differs from the base config"
        fi
    done

    # The face's own copy
    changes=$(config_changes "${saved}")
    if [[ -n "${changes}" ]]; then
        num_updated=$((num_updated + 1))
        if (( num_updated == 1 )); then
            echo "  in ${saved#${test_dir}/} and the other face configs:"
            sed 's/^/    /' <<< "${changes}"
        fi
        if applying; then
            update_config "${saved}"
        fi
    fi

    # The config in imi_dir/config_dir: made from the face's copy if missing
    if [[ ! -f "${config}" ]]; then
        num_made=$((num_made + 1))
        if (( num_made == 1 )); then
            echo "  make ${config} from ${saved#${test_dir}/}, and the same for every face without one"
        fi
        if applying; then
            mkdir -p "$(dirname "${config}")"
            cp "${saved}" "${config}"
            update_config "${config}"
        fi
    elif [[ -n "$(config_changes "${config}")" ]]; then
        num_updated=$((num_updated + 1))
        if applying; then
            update_config "${config}"
        fi
    fi
    if applying || [[ -f "${config}" ]]; then
        check_keys "${config}"
    else
        check_keys "${saved}"
    fi
done
echo "  ${num_updated} config(s) to update, ${num_made} to make in ${imi_dir}/${config_dir}"

#--------------------------------------------------------------------------
# 5. Old run script templates and run scripts
#--------------------------------------------------------------------------
echo ""
echo "Old run script templates (replaced with ${run_template}) and old run scripts (deleted):"
num_templates=0
for template in "${test_dir}"/*/template_run/gchp_ch4_run.template \
                "${test_dir}"/*/hemco_prior_emis/gchp_ch4_run.template; do
    cmp -s "${run_template}" "${template}" && continue
    num_templates=$((num_templates + 1))
    if (( num_templates == 1 )); then
        echo "  replace ${template#${test_dir}/}, and the same in every face"
    fi
    if applying; then
        cp "${run_template}" "${template}"
    fi
done
num_old=0
for old_script in "${test_dir}"/*/jacobian_runs/*/*.run.old; do
    num_old=$((num_old + 1))
    if (( num_old == 1 )); then
        echo "  delete ${old_script#${test_dir}/}, and the same in every run"
    fi
    if applying; then
        rm -f "${old_script}"
    fi
done
echo "  ${num_templates} template(s) to replace, ${num_old} old run script(s) to delete"

#--------------------------------------------------------------------------
# 6. Checks after the changes
#--------------------------------------------------------------------------
echo ""
if ! applying; then
    echo "Dry run done. Nothing was changed. Run with --apply to make these changes."
    exit 0
fi

echo "Old paths still left in text files:"
num_left=0
while IFS= read -r -d '' file; do
    num_left=$((num_left + 1))
    if (( num_left <= 10 )); then
        echo "  ${file}"
    fi
done < <(files_with_old_paths "${dirs[@]}")
echo "  ${num_left} file(s)"

echo "Links that point to nothing (gchp_restart.nc4 is skipped: the run script sets it):"
num_broken=0
num_broken_gchp=0
while IFS= read -r -d '' link; do
    [[ "${link##*/}" != gchp_restart.nc4 ]] || continue
    [[ ! -e "${link}" ]] || continue
    target=$(readlink "${link}")
    if [[ "${target}" == "${imi_dir}/GCHP/build/bin/"* ]]; then
        num_broken_gchp=$((num_broken_gchp + 1))
        continue
    fi
    num_broken=$((num_broken + 1))
    if (( num_broken <= 10 )); then
        echo "  ${link#${test_dir}/} -> ${target}"
    fi
done < <(links_under "${dirs[@]}")
echo "  ${num_broken} link(s), not counting ${num_broken_gchp} link(s) to GCHP executables in ${imi_dir}/GCHP/build/bin"
echo "Done."

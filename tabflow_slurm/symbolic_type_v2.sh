#!/bin/bash

ROOT=$1
METHOD=$2
PREFIX=$3

for type in regression multiclass binary; do
    experiment="$ROOT/${PREFIX}_${type}_${METHOD}"
    data_dir="$experiment/data"

    if [[ ! -d "$data_dir" ]]; then
        echo "Missing source directory: $data_dir"
        continue
    fi

    for config_dir in "$data_dir"/*; do
        [[ -d "$config_dir" ]] || continue

        for task_dir in "$config_dir"/*; do
            [[ -d "$task_dir" ]] || continue

            source=$(realpath "$task_dir")
            link="$ROOT/$PREFIX/data/${config_dir##*/}/${task_dir##*/}"
            mkdir -p "$(dirname "$link")"

            if [[ -e "$link" || -L "$link" ]]; then
                echo "Skipping existing path: $link"
            else
                ln -s "$source" "$link"
                echo "Linked: $link -> $source"
            fi
        done
    done
done
#!/bin/bash

SOURCE=$1
DESTINATION=$2

mkdir -p "$DESTINATION"

find "$SOURCE" -mindepth 1 -maxdepth 1 -type d -print0 |
while IFS= read -r -d '' folder; do
    name=${folder##*/}
    link="$DESTINATION/$name"

    if [[ -e "$link" || -L "$link" ]]; then
        echo "Skipping existing path: $link"
    else
        ln -s "$folder" "$link"
    fi
done
#!/bin/zsh
# Download the papers listed in 01_literature/pdfs/README.md into that folder (skips files already there).
# Run: zsh scripts/fetch_pdfs.sh
cd "$(dirname "$0")/../01_literature/pdfs" || exit 1
grep -E '^\| [0-9]' README.md | while IFS='|' read -r _ file _ url _; do
  file=${file// /}; url=${url// /}
  if [[ -s $file ]]; then echo "have $file"; continue; fi
  if curl -sfL -A "Mozilla/5.0 (research download)" -o "$file" "$url" && head -c 4 "$file" | grep -q '%PDF'; then
    echo "ok   $file ($(du -h "$file" | cut -f1))"
  else
    echo "FAIL $file <- $url"; rm -f "$file"
  fi
  sleep 3   # be polite to arxiv.org
done

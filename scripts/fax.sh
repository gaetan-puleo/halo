#!/bin/sh
# timing-only variants of k_fa_d: scripts/fax.sh "0 1 2 ..." (FA_X bit mask, engine/ink.hip), FAXD="-D..." -> pp tok/s and the
# k_fa_d / k_tab_d / k_prep_b ms of the INK_PROF=2 profile at N (2048) tokens
cd "$(dirname "$(readlink -f "$0")")/.."
M=${HALO_INK_MODEL:-$HOME/models/inkling-2-mini/Inkling-2-Mini-UD-Q8_K_XL.gguf}
CMD=$(make -n -B build/ink.hsaco | grep ink.hip)
for x in $1; do
  $(echo "$CMD" | sed "s|-o build/ink.hsaco|-DFA_X=$x $FAXD -o build/inkx.hsaco|") 2>&1 | grep error
  $(echo "$CMD" | sed "s|-o build/ink.hsaco|-DFA_X=$x $FAXD -S -o build/inkx.s|") 2>&1 | grep error
  S=$(grep -E "^\s+\.(name|private_segment_fixed_size):" build/inkx.s | paste - - | awk '$4>0{printf "SCRATCH %s %s ",$2,$4}')
  [ -n "$S" ] && { echo "FA_X=$x $FAXD: $S"; continue; }
  for try in 1 2 3; do
    R=$(INK_PP=${N:-2048} INK_PROF=2 flock ~/gpu.lock timeout 300 ./build/ink $M build/inkx.hsaco 1 1 2>&1 | grep -E "k_fa_d|k_tab_d|k_prep_b|^prefill|hang" | tail -4 | awk '/hang/{printf "HANG "} /prefill/{printf "%s tok/s ",$7} /k_/{printf "%s %.1f ",$1,$3/1000}')
    [ -n "$R" ] && break
  done
  echo "FA_X=$x $FAXD: $R"
done

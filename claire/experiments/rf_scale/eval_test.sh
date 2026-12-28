#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
./results/rf2_1m_eval4k eval results/rf2_1071936_s1.bin

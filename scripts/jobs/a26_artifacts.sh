#!/usr/bin/env bash
# The HF paths scripts/jobs/a26.tasks reads (organisms and align stages), one line, for ARTIFACTS= of pod_bootstrap.sh.
# E32 / E33 stages are named with their timestamps because `latest` on the pod resolves them from what was pulled.
echo runs/e1_mixed_sports_kl-20261125-152414 runs/e12_org_user-20261212-135646 \
  $(grep -o 'runs/[a-z0-9_]*-[0-9]*-[0-9]*/align' "$(dirname "$0")/a26.tasks" | sort -u | tr '\n' ' ') \
  runs/e32_t_bfsft_s0-20261218-153524/align runs/e32_t_bfsft_s2-20261218-153526/align \
  runs/e33_t_bfsftadv_s0-20261218-195526/align runs/e33_t_bfsftadv_s2-20261218-211803/align \
  runs/e33_t_sftadv_s0-20261218-195528/align runs/e33_t_sftadv_s2-20261218-211821/align

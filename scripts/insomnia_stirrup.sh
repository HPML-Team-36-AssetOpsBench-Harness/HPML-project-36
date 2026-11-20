#!/usr/bin/env bash
# Submit with sbatch -A edu -p short -c 4 --mem=12G -t 12:00:00.
set -euo pipefail
umask 077
root=${HPML_ROOT:-"$HOME/hpml-stirrup"}
aob=${AOB_PATH:-$root/AssetOpsBench-cpu}
scripts=$(cd "$(dirname "${HPML_DRIVER:-$0}")" && pwd)
python=$aob/.venv/bin/python

case ${1:-run} in
  prepare)
    # Only this job holds the random admin password for its disposable database.
    : "${COUCHDB_PASSWORD:?}" "${HPML_JOB_DIR:?}"
    test -f "$HPML_JOB_DIR/local.ini"
    exec "$python" "$aob/src/couchdb/init_data.py" --reset "$2"
    ;;
  worker)
    uv=$root/tools/uv-x86_64-unknown-linux-gnu/uv
    exec env -i /usr/bin/bwrap --die-with-parent --unshare-user --unshare-pid --unshare-ipc --unshare-uts \
      --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib \
      --symlink usr/lib64 /lib64 --ro-bind /etc /etc --dev /dev --proc /proc \
      --tmpfs /tmp --dir /tmp/home --ro-bind "$aob" "$aob" --tmpfs "$aob/.git" \
      --ro-bind "$root/tools/python" "$root/tools/python" \
      --tmpfs "$aob/src/couchdb/scenarios_data" \
      --ro-bind "$HPML_JOB_DIR/worker.env" "$aob/.env" --ro-bind "$uv" /tools/uv-bin \
      --ro-bind "$HPML_JOB_DIR/uv" /tools/uv \
      --ro-bind "$scripts/../optimize/stirrup_worker.py" /worker.py --chdir /tmp \
      --setenv HOME /tmp/home --setenv PATH "$aob/.venv/bin:/tools:/usr/bin:/bin" \
      --setenv UV_NO_SYNC 1 --setenv UV_OFFLINE 1 --setenv STIRRUP_MODEL "litellm_proxy/$HPML_TASK_MODEL" \
      --setenv LITELLM_BASE_URL "$OPENAI_API_BASE" --setenv LITELLM_API_KEY "$OPENAI_API_KEY" \
      "$python" /worker.py
    ;;
esac

: "${SLURM_JOB_ID:?Submit on a CPU compute node}"
export HPML_DRIVER="$scripts/insomnia_stirrup.sh"
export HPML_JOB_DIR
HPML_JOB_DIR=$(mktemp -d "${TMPDIR:-/tmp}/stirrup.XXXXXXXX")
export SCENARIOS_DATA_DIR="$root/scenarios"
set +eu
source /etc/profile
set -e
module load apptainer/1.4.5
set -u
cd "$HPML_JOB_DIR"
mkdir data
# Bind CouchDB to loopback and use different secrets for each job.
dbport=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
export COUCHDB_URL="http://127.0.0.1:$dbport" COUCHDB_USERNAME=admin
export COUCHDB_PASSWORD=$(openssl rand -hex 24)
export OPENAI_API_KEY=$(openssl rand -hex 24)
export HPML_TASK_MODEL=qwen/qwen3.5-9b
export HPML_REFLECTION_MODEL=openai/gpt-5.4-mini
export HPML_FMSR_MODEL=openai/gpt-5.4-mini
cat >local.ini <<EOF
[admins]
admin = $COUCHDB_PASSWORD
[couchdb]
single_node = true
database_dir = /job/data
view_index_dir = /job/data
[chttpd]
bind_address = 127.0.0.1
port = $dbport
EOF
printf 'COUCHDB_URL=%s\nCOUCHDB_USERNAME=admin\nCOUCHDB_PASSWORD=%s\n' "$COUCHDB_URL" "$COUCHDB_PASSWORD" >worker.env
# MCP's stdio launcher filters environment variables. Keep its uv offline.
printf '#!/bin/sh\nexport UV_OFFLINE=1 UV_NO_SYNC=1\nexec /tools/uv-bin "$@"\n' >uv
chmod 700 uv
export ERL_FLAGS="+S 2:2"
apptainer exec --cleanenv --env "ERL_FLAGS=$ERL_FLAGS" -B "$PWD:/job" \
  -B "$PWD/local.ini:/opt/couchdb/etc/local.d/job.ini" "$root/images/couchdb-3.4.sif" \
  /opt/couchdb/bin/couchdb >couch.log 2>&1 &
dbpid=$!
trap 'kill "$dbpid" ${lmpid:+"$lmpid"} 2>/dev/null || true' EXIT
ready() {
  local pid=$1 url=$2
  for ((i=0; i<180; i++)); do
    kill -0 "$pid" || return 1
    if curl -fsS "$url" >/dev/null 2>&1; then return; fi
    sleep 2
  done
  return 1
}
if ! ready "$dbpid" "$COUCHDB_URL/_up"; then
  sed "s/$COUCHDB_PASSWORD/[redacted]/g" couch.log | tail -20 >&2
  exit 1
fi
echo "Dedicated CouchDB ready"
if [[ ${1:-run} == database-check ]]; then exit 0; fi
test -s "$root/tokenrouter.key"
"$python" "$scripts/tokenrouter_relay.py" "$root/tokenrouter.key" relay.port >relay.log 2>&1 &
lmpid=$!
for ((i=0; i<100; i++)); do
  kill -0 "$lmpid"
  if [[ -s relay.port ]]; then break; fi
  sleep 0.1
done
read -r lmport < relay.port
export OPENAI_API_BASE="http://127.0.0.1:$lmport/v1"
printf 'FMSR_MODEL_ID=litellm_proxy/%s\nLITELLM_BASE_URL=%s\nLITELLM_API_KEY=%s\n' \
  "$HPML_FMSR_MODEL" "$OPENAI_API_BASE" "$OPENAI_API_KEY" >>worker.env
# Bubblewrap needs a bind destination inside the read-only upstream checkout.
touch "$aob/.env"
printf '{"check_tools":true,"prompt":""}\n' | bash "$HPML_DRIVER" worker
if [[ ${1:-run} == tool-check ]]; then exit 0; fi
echo "TokenRouter relay ready"
export LITELLM_LOCAL_MODEL_COST_MAP=True
if [[ ${1:-run} == api-check ]]; then
  "$python" - <<'PY'
import os

from litellm import completion

for model in (os.environ["HPML_TASK_MODEL"], os.environ["HPML_REFLECTION_MODEL"]):
    result = completion(
        model="openai/" + model,
        messages=[{"role": "user", "content": "Call probe."}],
        tools=[{"type": "function", "function": {"name": "probe", "parameters": {"type": "object"}}}],
        tool_choice={"type": "function", "function": {"name": "probe"}},
    )
    assert result.choices[0].message.tool_calls[0].function.name == "probe"
    print(f"TokenRouter tool call verified through relay for {model}")
PY
  exit 0
fi
for action in prepare worker; do
  printf '#!/bin/bash\nexec bash "%s" "%s" "$@"\n' "$HPML_DRIVER" "$action" >"$action"
  chmod 700 "$action"
done
export PYTHONPATH="$root/gepa-lib:$aob/src"
"$python" "$scripts/../optimize/stirrup_gepa.py" \
  --scenarios "$SCENARIOS_DATA_DIR" --split "$scripts/../splits/splits.json" \
  --prepare "$PWD/prepare" --rollout "$PWD/worker" --reflection-model "openai/$HPML_REFLECTION_MODEL" \
  --out "$root/results/tokenrouter-qwen3.5-9b-seed0" >"$root/results/$SLURM_JOB_ID.log" 2>&1

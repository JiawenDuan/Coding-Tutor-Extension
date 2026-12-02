#!/usr/bin/env bash
# 仅提交用：对已有的 completion.jsonl 跑 coding test（recall + pass）。
# 会原地改写 EvoCodeBench 的 Source_Code，多个作业必须串成一条链。
# 需要 export：PROJECT_ROOT TUTOR_MODEL ITERATION，以及 TUTOR_SETTING（这轮是 vanilla_base）。
#SBATCH --job-name=coding-test
#SBATCH --output=/data/wangjian/Coding-Tutor-Extension/slurm-logs/%x-%j.out
#SBATCH --error=/data/wangjian/Coding-Tutor-Extension/slurm-logs/%x-%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=48:00:00

set -euo pipefail
[ -n "${PROJECT_ROOT:-}" ] || { echo "错误: PROJECT_ROOT 未设置"; exit 1; }
[ -n "${TUTOR_MODEL:-}" ] || { echo "错误: TUTOR_MODEL 未设置"; exit 1; }
[ -n "${ITERATION:-}" ] || { echo "错误: ITERATION 未设置"; exit 1; }

source /home/wangjian/miniconda3/etc/profile.d/conda.sh
conda activate jiawen
cd "$PROJECT_ROOT"
echo "coding test: TUTOR_SETTING=${TUTOR_SETTING:-vanilla} ITERATION=$ITERATION TUTOR_MODEL=$TUTOR_MODEL"
bash "$PROJECT_ROOT/scripts/run/run_coding_test_final_round.sh" "$TUTOR_MODEL" "$ITERATION"

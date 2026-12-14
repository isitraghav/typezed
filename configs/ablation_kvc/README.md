# KVC ablations (run on the RTX 4050 laptop, one run each, seed 0)

12k-step screens on the KVC development sets, scored on the 2,000 validation users with
scripts/fewshot_val.py; compare single-pair (G = 1) global EER, raw and calibrated (qcal).
Every arm changes one thing from its task's reference (`d_ref` desktop, `m_ref` mobile):
SupCon loss, one whole sentence per sample, 32 people x 8 sentences, width 192.
Local memory settings (crop 160, activation checkpointing) are the same for every arm.
Queue and status: runs/queue/ (scripts/run_queue.py).

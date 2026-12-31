# Muse TP2 precision follow-up

Historical MRCR 8.316, AA-LCR 44/94 and previously measured histories are diagnostic only. Preserve all failures and all-position KL alongside answer-only measurements.

Use quality_manifest.json to separate calibration, development and untouched validation. Fit on calibration, select on development, freeze before validation. Compare INT8, G32/I8 and G32/BF16. Screen independent K/V 3% range reduction, joint 3% and 6%, and group reconstruction error minimization. Compare against unchanged G32/I8 with identical local precision. Select only candidates improving calibration KL and check NLL, top-1 and worst-case losses on development. Keep stock in a tie or conflict. Never retune using validation.

Assess actual reference likelihood and independent functional generations, including a fresh long history. KL alone cannot determine quality. Reuse immutable recordings for rescoring. Never reuse KV across changed precision, weights, builds or writer policy.

Independent functional holdout: AA-LCR 1–3, 36–40, 80–81 and 98–99. No shared filenames with the initial 41 questions. Fixed order, target-only, low effort and 1,536-token cap. Use the same short-answer grading rubric. Score values without route labels where possible. Do not count as 12 independent document sets.

Selection freeze. No calibration candidate advanced. Key-only and value-only clipping both lost on development mean KL, NLL and maximum KL. Keep original writer. No packed reader change. Validation arms BF16, INT8, original G32/I8 and G32/BF16. Primary capacity candidate G32/I8. Leave active streaming disabled. Keep INT8 override. A validation failure is reported without further tuning.

# Deviations from the plan

Changes made after the pre-registration point (M3). None of these alter a study endpoint, a tie margin or a decision rule.

| Date | What changed | Why | Effect on results |
|---|---|---|---|
| 2026-12-08 | Recalibration tables gained reporting columns: frozen-baseline hit rates (floor and target), frozen referral rate, `Recal_helps` | At IDRiD the frozen thresholds already met the 0.90 floor, so the pre-registered "labels needed" alone did not show whether recalibration helps | None: extra columns only |
| 2026-12-08 | Web parity gate changed from "max abs(dp) < 0.02 on 3 images" to "same top grade and same referral side on 20 images, max abs(dp) <= 0.05", with Python's own JPEG re-encoding noise shown for scale | First run: 2/3 images at 0.0025, one at 0.039 with the same grade; JPEG decoding differs between browsers and OpenCV and CLAHE amplifies it. 3 images were too few to judge | Engineering gate for the demo app only; no effect on the study |
| 2026-12-08 | Parity probability limit: max abs(dp) <= max(0.05, Python's own JPEG re-encode change for that image) | 20-image run: 20/20 identical grades and referral decisions; the 3 images over 0.05 (0.103, 0.054, 0.076) all had larger Python re-encode changes (0.268, 0.106, 0.327), i.e. they are inherently fragile images, not browser errors | Engineering gate only. Observation kept for the write-up: some images change by up to 0.33 in probability under an invisible JPEG re-save |

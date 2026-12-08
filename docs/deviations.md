# Deviations from the plan

Changes made after the pre-registration point (M3). None of these alter a study endpoint, a tie margin or a decision rule.

| Date | What changed | Why | Effect on results |
|---|---|---|---|
| 2026-12-08 | Recalibration tables gained reporting columns: frozen-baseline hit rates (floor and target), frozen referral rate, `Recal_helps` | At IDRiD the frozen thresholds already met the 0.90 floor, so the pre-registered "labels needed" alone did not show whether recalibration helps | None: extra columns only |
| 2026-12-08 | Web parity gate changed from "max abs(dp) < 0.02 on 3 images" to "same top grade and same referral side on 20 images, max abs(dp) <= 0.05", with Python's own JPEG re-encoding noise shown for scale | First run: 2/3 images at 0.0025, one at 0.039 with the same grade; JPEG decoding differs between browsers and OpenCV and CLAHE amplifies it. 3 images were too few to judge | Engineering gate for the demo app only; no effect on the study |

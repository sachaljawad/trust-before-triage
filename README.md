# Trust Before Triage

**Team:** Syed Taha Taimur and Mohammad Sachal Jawad

Uncertainty-aware diabetic retinopathy referral: 4 uncertainty methods × 2 backbones, trained on APTOS 2019 and tested on two unseen clinics (IDRiD, Messidor-2), plus a free in-browser web app on Cloudflare Pages.

- **Live site:** https://trust-before-triage.msachaljawad.workers.dev
- **Plan, rules and schedule:** [PLAN.md](PLAN.md)
- **Run order:** `notebooks/01_prepare` → `02_train` → `03_evaluate` → `04_export` → deploy `web/` (PLAN.md §8)

Research prototype, not a medical device. Datasets are not redistributed here. IDRiD sample images in the app are CC BY 4.0 (Porwal et al., 2018). Messidor-2 images are courtesy of the Messidor program partners and LaTIM (Decencière et al. 2014; Abràmoff et al. 2013), with grades from Krause et al. 2018.

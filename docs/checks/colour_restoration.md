# Colour restoration for the U-MRG-14K test images

Checked 4 November 2026.
- **Target:** the 496 test items in colour modalities (endoscopy 195, pathology 166, fundus 84, dermoscopy 51). U-MRG-14K stores them grey (R = G = B). Ultrasound, OCT, mammography and the other modalities were checked too (§5).
- **Data:**
  - U-MRG-14K test parquet at `c09466be`.
  - Item flags from `research_notes/…/umrg_test_item_flags.csv`.
  - U-MRG-6K test parquet at `d131579b`. This was already downloaded by the U-MRG-6K check (`docs/checks/umrg6k.md`).
- **Downloads made for this check:** about 181 MB in total, almost all of it by HTTP range requests on remote zips. Only the needed members were fetched (§8).

---

## 0. Verdict

| Question | Answer |
|---|---|
| Can colour be restored? | **Yes, for 351 of 496 colour items (70.8%) with no login, and 386 (77.8%) with a free Hugging Face login. Most of these are bit-exact up to rounding ties.** The 110 EndoVis surgical frames are the only items with no route (§3). |
| How was the grey made? | The exact forward pipeline was recovered and reproduces the U-MRG grey image to **≥ 99.95% of pixels exactly, max \|Δ\| = 1**. This holds for all 267 items tested from 8 sources (§1). The steps are: a 1024² colour image, then a truncating libpng-style ITU-R 601 luma (`(9797R + 19234G + 3737B) >> 15`, which is what `cv2.imread(…, IMREAD_GRAYSCALE)` returns for PNG), then a float bicubic resize to 840 (a = −0.75, no antialiasing). |
| Does the restored colour match what the authors had? | **Yes.** The U-MRG-6K test split ships the authors' own 840² colour images for 136 endoscopy and dermoscopy items, with the R and B channels swapped. Our restorations equal them bit-for-bit up to ±1 rounding ties: NeoPolyp 21/21, UWaterloo 11/11 and CVC-ClinicDB 20/20, each ≥ 99.95% of pixels exact. |
| Does the restored image line up with the masks? | **Yes.** The geometry is identical to the U-MRG image, so the released masks apply unchanged. Overlays of 17 items across 9 sources were checked visually. |
| Clean subsets | **Shared strict clean: 167/167 colour items restorable with no login.** MedReasoner-clean: 244/279 with no login, and 279/279 with an HF login (G1020). |
| IDs → original files | **Deterministic for every source except EndoVis**, whose exact release is unidentified (§3). |
| Redistribution | **Ship a script plus a manifest, not images.** Every source is research-only or non-commercial, or has unclear terms (§6). |

**Per-source verdicts (colour modalities)**

| Source (family) | Modality | Items / images | Best route | Fidelity to U-MRG | Verdict | Effort |
|---|---|---|---|---|---|---|
| NeoPolyp (BP) | Endo | 21 / 20 | U-MRG-6K colour, or UniBiomed BP-format | exact (21/21 verified) | **feasible** | minutes |
| PolypGen (BP) | Endo | 22 / 19 | U-MRG-6K colour | authors' own colour (luma vs 14K MAE ≤ 0.11) | **feasible** | minutes |
| CVC-ClinicDB (IMIS) | Endo | 20 / 20 | U-MRG-6K colour, or the original frames | exact (20/20 verified) | **feasible** | minutes |
| Kvasir-SEG (SA-Med2D) | Endo | 22 / 20 | U-MRG-6K colour; Simula originals are near-exact | 6K: authors' own; originals: MAE ≤ 0.34, max 10 | **feasible** | minutes |
| EndoVis `seq_*` | Endo | 110 / 40 | none identified | – | **not feasible now** | provenance + registration |
| ISIC 2018 (BP) | Derm | 20 / 20 | U-MRG-6K colour; gated BiomedParseData; originals only approximate | 6K: authors' own; originals: MAE 0.4–0.8 | **feasible** (via 6K) | minutes |
| PH2 (IMIS-style) | Derm | 20 / 20 | U-MRG-6K colour | authors' own (luma MAE ≤ 0.18) | **feasible** (via 6K) | minutes |
| UWaterloo skin (BP) | Derm | 11 / 11 | U-MRG-6K or UniBiomed | exact (11/11) | **feasible** | minutes |
| DRIVE (BP) | Fundus | 9 / 5 | UniBiomed `DRIVE.zip` | exact (9/9) | **feasible** | minutes |
| REFUGE (BP) | Fundus | 40 / 20 | UniBiomed `REFUGE.zip` | exact (40/40) | **feasible** | minutes |
| G1020 (BP) | Fundus | 35 / 20 | gated BiomedParseData `G1020.zip` | expected exact; not tested | **partially** (needs HF login) | ~1 h after accepting the gate |
| GlaS (BP) | Path | 59 / 20 | UniBiomed `GlaS.zip` | exact (59/59) | **feasible** | minutes |
| PanNuke (BP) | Path | 106 / 19 | UniBiomed `PanNuke.zip` | exact (106/106) | **feasible** | minutes |
| SICAPv2 tile | Path | 1 / 1 | Mendeley `SICAPv2.zip` (CC BY 4.0) | exact (1/1) | **feasible** | minutes |

"Exact" means ≥ 99.95% of pixels identical to U-MRG's grey after re-applying the grey pipeline, with max \|Δ\| = 1. "Authors' own" means the colour image that the authors themselves published in U-MRG-6K.

---

## 1. The U-MRG image pipeline, recovered

### 1.1 The forward model

```python
import numpy as np
from PIL import Image

def stage0_to_1024(rgb, family):
    """BiomedParse family: the BiomedParse-format 1024x1024 file is used as is.
    IMIS-Bench / SA-Med2D / SICAPv2 originals: centre zero-pad to square, then PIL bicubic to 1024."""
    if family == "biomedparse":
        return rgb
    h, w = rgb.shape[:2]; s = max(h, w)
    sq = np.zeros((s, s, 3), np.uint8); y, x = (s - h) // 2, (s - w) // 2
    sq[y:y + h, x:x + w] = rgb
    return np.asarray(Image.fromarray(sq).resize((1024, 1024), Image.Resampling.BICUBIC))

def libpng_grey(rgb):  # cv2.imread(png, IMREAD_GRAYSCALE): libpng rgb_to_gray(0.299, 0.587), truncating
    r, g, b = (rgb[..., k].astype(np.int64) for k in range(3))
    return np.where((r == g) & (g == b), r, (9797 * r + 19234 * g + 3737 * b) >> 15).astype(np.uint8)

def bicubic840(a):  # Keys a=-0.75, half-pixel centres, no antialias, edge replicate, float, round
    ...             # (separable; reference implementation in resamplers.py, §8)

umrg_grey_840   = bicubic840(libpng_grey(stage0_to_1024(src, family)))   # = U-MRG-14K image (R=G=B)
umrg_colour_840 = bicubic840(stage0_to_1024(src, family))                # per channel = restored colour
```

### 1.2 How the model was identified (DRIVE and NeoPolyp, 1024² BiomedParse-format sources)

| Grey conversion → 840 resize | Pixels exact |
|---|---|
| PIL `convert('L')` (rounded 601 luma) → PIL LANCZOS, the best PIL filter | 51% (MAE 0.50, bias +0.47) |
| floor(601 luma) → PIL LANCZOS | 77% |
| floor(601 luma) → bicubic a = −0.75 (float) | 97.8% |
| libpng luma → bicubic a = −0.75, OpenCV 8-bit fixed-point emulation | 97.5% (max 1) |
| **libpng luma → bicubic a = −0.75 (float)** | **99.998% (max 1)** |

- **The residual pixels sit at rounding ties.** On DRIVE #21, 13 of 705,600 pixels differ, all with a fractional part in [0.45, 0.55).
- **Grey conversion happens before the resize.** Resizing the colour image first is worse.
- **Implementation is inferred, not confirmed.**
  - The truncating libpng conversion and the BGR channel order of the 6K colour images both point to OpenCV I/O.
  - Our bit-exact OpenCV 8-bit emulation of `INTER_CUBIC` does *not* match. The 840 resize is therefore float-precision bicubic, as with torch, or OpenCV on float data.
  - No construction code is released.
- **The 1024 stage of the non-BiomedParse families** was identified on CVC-ClinicDB (384×288) and the SICAPv2 tile (512²). Pad-to-square plus PIL bicubic gave 99.95–99.99% exact. The alternatives were worse:
  - stretch, pad-then-OpenCV-cubic and Lanczos: ≤ 87%;
  - odd-padding variants on Kvasir: ≤ 39% when the extra row goes first.
- **This is not the geometry the box bug implies.** The scaling bug's (1024/W, 1024/H) factor would correspond to a stretch. The image geometry is a pad, so the bug is coordinate arithmetic, not an image transform.

### 1.3 Full verification (every test item of the fetched sources)

| Source | Items | Images | Pixels exact (min) | Max \|Δ\| | Max MAE |
|---|---|---|---|---|---|
| DRIVE | 9 | 5 | 0.99998 | 1 | 0.0000 |
| REFUGE | 40 | 20 | 0.99999 | 1 | 0.0000 |
| NeoPolyp | 21 | 20 | 0.99998 | 1 | 0.0000 |
| UWaterloo | 11 | 11 | 0.99998 | 1 | 0.0000 |
| GlaS | 59 | 20 | 0.99998 | 1 | 0.0000 |
| PanNuke | 106 | 19 | 0.99987 | 1 | 0.0001 |
| CVC-ClinicDB | 20 | 20 | 0.99947 | 1 | 0.0005 |
| SICAPv2 tile | 1 | 1 | 0.99980 | 1 | 0.0002 |
| Kvasir-SEG (Simula originals) | 22 | 20 | 0.697 | 10 | 0.34 |

- **Kvasir.** The geometry is right: pad with a floor offset, then PIL bicubic. The residual is spread thinly, with corr ≥ 0.9999. It is consistent with SA-Med2D having decoded the JPEGs with a different decoder, but that is not verified. The authors' own colour in U-MRG-6K avoids the issue.
- **Restored colour versus the grey.** Grey conversion and resizing do not commute under rounding and clipping, so the luma of the restored 840 colour image is not identical to the U-MRG grey:
  - for the exact sources it is within ±1 grey level on ≥ 99.78% of pixels, max \|Δ\| ≤ 12;
  - the authors' own 6K colour images behave the same, with luma vs 14K grey MAE ≤ 0.18 and max ≤ 18.
- **If identical luma is needed,** add the per-pixel residual to all three channels. This "luma-locked" variant is not implemented.

### 1.4 The U-MRG-6K colour images are the authors' pre-grey colour images

`cmp_6k.py` compares our restoration with the R↔B-swapped 6K colour image for the same item:

| Source | n | Ours vs 6K, pixels exact | Max \|Δ\| |
|---|---|---|---|
| NeoPolyp | 21 | 0.99997–1.00000 | 1 |
| UWaterloo | 11 | 0.99999–1.00000 | 1 |
| CVC-ClinicDB | 20 | 0.99949–0.99988 | 1 |
| Kvasir-SEG (from Simula JPEGs) | 22 | 0.63–0.84 | 20 |

So the 6K colour images are `bicubic840(colour_1024)`, the same pipeline. For ISIC, PH2 and PolypGen, which we could not reproduce from open originals, the 6K colour is therefore the right restored image. Their luma matches the 14K grey as closely as our exact restorations do (MAE median 0.08–0.16).

---

## 2. Routes to the colour sources

| Route | What | Access | Licence as published | Notes |
|---|---|---|---|---|
| **U-MRG-6K test** (`zzzyzh/U_MRG_6k` @ `d131579b`, `data/test-00000-of-00001.parquet`, 261.7 MB) | 840² colour, **BGR stored as RGB**, for 136 items: endoscopy 85 = NeoPolyp 21, PolypGen 22, CVC 20, Kvasir 22; dermoscopy 51 = ISIC 20, PH2 20, UWaterloo 11 | ungated HF | no licence on the card (same as 14K) | Swap R↔B. Already 840² and aligned to the masks. No EndoVis, fundus or pathology. |
| **UniBiomed mirror** (`Luffy503/UniBiomed` @ `34c3e417`) | BiomedParse-format 1024² RGBA PNGs, `train/` and `test/` | ungated HF; per-dataset zips (DRIVE 23 MB … PanNuke 9.0 GB) support range requests | card says Apache-2.0, but it states "we are not the authors of the original datasets"; upstream terms apply | Has DRIVE, REFUGE, GlaS, PanNuke, NeoPolyp, UWaterloo, OCT-CME, BUSI, CAMUS, … Its SICAPv2 uses different tile names (`-1…-4` suffixes), so the original Mendeley tile was used. No ISIC, G1020, PolypGen or MMs. |
| **BiomedParseData** (`microsoft/BiomedParseData`) | the same BiomedParse format, the canonical copy | **gated** (HF login + accept, `gated: auto`) | CC BY-NC-SA 4.0 | Adds `G1020.zip` (1.0 GB), `ISIC.zip` (4.4 GB) and `PolypGen.zip` (1.18 GB). Not tested: no token was used. |
| **ISIC archive** | ISIC 2018 Task 1-2 Test Input zip (2.37 GB; all 20 ISIC test items are in it), plus a per-image API | public, range-able (`isic-archive.s3.amazonaws.com/challenges/2018/…`) | per image: **13 CC-0, 7 CC-BY-NC** (from the API) | BiomedParse also applied a joint 0.5–99.5 percentile clip and min–max rescale before the 1024 resize. With that emulated, MAE is 0.43–0.75 (max 12–29) on 4 images. Without it, MAE reaches 45. Approximate only. |
| **Kvasir-SEG** (`datasets.simula.no/downloads/kvasir-seg.zip`, 46.2 MB) | originals, JPEG | public (Python's CA bundle rejects the server chain; curl works) | research and education only; commercial use forbidden without permission; cite | Mapping: the SA-Med2D case id is the file name `Kvasir-SEG/images/<id>.jpg`. |
| **CVC-ClinicDB** | 612 original frames, TIFF | The official page (polyp.grand-challenge.org/CVCClinicDB) gives terms, but its static HTML has no download URL. Other copies: IMed-361M `cvc_clinicdb.zip` (58 MB, gated auto); an ungated community PNG mirror `berkaytrhn/cvc-clinicdb` @ `07f1aae5`, which was used here for the check only. | research and education only, no commercial use | Mapping: the ID's leading number is the frame, `Original/<n>.tif`. |
| **SICAPv2** (Mendeley Data 10.17632/9xxm58dvs3.2, `SICAPv2.zip` 2.16 GB, sha256 `a28aa6a0…`) | 512² tiles | public, range-able | **CC BY 4.0** | Mapping: `SICAPv2/images/<tile>.jpg` (the ID minus `_000`). |
| **PH2** (ADDI, FCUP) | 768×560 BMP | registration form; **the site timed out from this machine** | free for research and benchmarking (per the project page) | Not needed: U-MRG-6K covers all 20. Mapping `IMDxxx` → `…/IMDxxx/IMDxxx_Dermoscopic_Image/IMDxxx.bmp`. |
| **PolypGen** (Synapse, DOI 10.7303/syn26376615) | originals | Synapse account + terms | Creative Commons; variant not confirmed | Not needed: covered by U-MRG-6K. |
| **G1020** | originals | no official download URL found (arXiv 2006.09158 gives none); third-party Kaggle/HF copies exist | unknown | Use the gated BiomedParseData `G1020.zip`. |
| **EndoVis** | robotic-surgery frames | EndoVis challenge data need grand-challenge registration; terms not re-checked | – | See §3. |

**ID mapping.** `map_sources.py` maps every item of the colour sources and the grey-check sources to one source file:
- **BiomedParse family:** the ID prefix gives `<Zip>/test/<prefix>_<modality>_<site>.png`. Every mirrored item (DRIVE, REFUGE, NeoPolyp, UWaterloo, GlaS, PanNuke, BUSI, LiverUS, CAMUS, FH-PS-AOP, OCT-CME, CDD-CESM) has exactly one match in the UniBiomed listings.
- **By ID:** Kvasir, CVC, ISIC, SICAPv2 and PH2.
- **U-MRG-6K:** item IDs are identical to 14K.

---

## 3. What cannot be restored now

- **EndoVis `seq_*` (110 items, 40 frames, 10 sequences).**
  - IDs run `seq_1…seq_10` with frames 0–299. The class names include clip applier, suction instrument and ultrasound probe, which are the EndoVis-2018 instrument set.
  - That does not cleanly match either the EndoVis-2017 layout (`instrument_dataset_k`, a different class set) or the EndoVis-2018 release structure. It is not in IMed-361M's public file list, the MedReasoner paper names only SA-Med2D, BiomedParse and IMIS-Bench as sources, and it is not in U-MRG-6K (the surgical-instrument super-category is excluded).
  - Restoring it needs the authors to name the release, plus EndoVis registration.
  - **Impact is limited.** All 110 items share videos with U-MRG train, so they are outside MedReasoner's clean subsets and the shared clean subset anyway.
- **G1020 (35 items)** needs the BiomedParseData gate to be accepted. After that it is the same procedure as the other BiomedParse sources, but it must be re-verified.

---

## 4. Coverage

Rows are modalities. Columns are the best route (6K = U-MRG-6K colour; UniBiomed; Mendeley; gated = BiomedParseData; none).

| Subset | 6K | UniBiomed | Mendeley | gated | none | Total | Restorable with no login |
|---|---|---|---|---|---|---|---|
| Full test | 136 | 214 | 1 | 35 | 110 | 496 | **351 (70.8%)** |
| MedReasoner-clean (`clean_MedReasoner`) | 136 | 108 | 0 | 35 | 0 | 279 | 244 (87.5%), and 279 with login |
| MedPLIB-clean | 101 | 214 | 1 | 35 | 110 | 461 | 316 (68.5%) |
| **Shared strict clean** | 59 | 108 | 0 | 0 | 0 | 167 | **167 (100%)** |

By modality (full test):
- dermoscopy 51/51 (6K);
- endoscopy 85/195 (6K; the other 110 are EndoVis);
- fundus 49/84, and 84/84 with login;
- pathology 166/166 (UniBiomed plus one Mendeley tile).

---

## 5. Ultrasound, OCT and the other modalities

| Source | Test items | Source image | Consequence |
|---|---|---|---|
| BUSI, LiverUS, CAMUS, FH-PS-AOP (US); CDD-CESM (mammography) | 20, 9, 40, 40; 23 | BiomedParse-format files are **R = G = B** on every pixel. U-MRG is reproduced at ≥ 99.998% exact (CAMUS 100%). | **Nothing lost; nothing to restore.** |
| OCT-CME | 17 | The BiomedParse-format file is a **pseudo-colour (viridis-like) rendering**: mean RGB 68/48/114. U-MRG kept its luma, reproduced at ≥ 99.999%. | Restorable exactly from UniBiomed, but the colour is synthetic. It matters only for BiomedParse and UniBiomed, which trained on that rendering. Optional. |
| IMIS-US3D `DATA_*` (TDSC-ABUS 2023) | 24 | B-mode 3-D breast US. IMed-361M is gated, so it was not fetched. | Grey by acquisition. |
| CT, MRI, X-ray | – | BiomedParse's intensity pipeline stacks one channel three times; IMIS and SA-Med2D are grey. | Grey by acquisition. |

---

## 6. Licence and redistribution

- **U-MRG-14K and U-MRG-6K carry no licence.** The images are derivatives of the source datasets, so the upstream terms govern.
- **Upstream terms (checked here):**
  - BiomedParseData: CC BY-NC-SA 4.0 (HF card).
  - PanNuke: CC BY-NC-SA 4.0, research only, must cite (TIA page).
  - Kvasir-SEG and CVC-ClinicDB: research and education only, no commercial use.
  - SICAPv2: CC BY 4.0.
  - ISIC: per image, CC-0 or CC-BY-NC.
  - SA-Med2D-20M: CC BY-NC-SA 4.0.
  - IMed-361M: Apache-2.0 card, gated.
- **Not re-checked here:** DRIVE, REFUGE, GlaS, NeoPolyp, G1020, PolypGen, PH2 and EndoVis.
- **Most doubtful:** the UWaterloo images. They come from the DermIS and DermQuest online atlases, and the watermarks are visible.
- **Recommendation:** do not publish restored images. Publish:
  1. a restoration script;
  2. a per-item manifest: item ID, route, archive member, stage-0 family, R↔B flag for 6K, and the SHA-256 of the U-MRG grey image;
  3. a built-in check that re-derives the U-MRG grey from the fetched source and flags any item that is below 99.9% exact or has max \|Δ\| > 1 (6K and Kvasir use a luma-MAE threshold instead).

  Users then fetch the sources under each source's own terms. Restored images stay internal for the experiments.
- **For the paper:** cite BiomedParseData as the canonical source of the BiomedParse-format images. Name the UniBiomed mirror as the ungated copy that was verified to reproduce U-MRG.

---

## 7. Suggested implementation and use (not done here: outside this task's directory)

- **Port into the benchmark package,** e.g. `benchmark/colour/restore.py` plus a manifest, from the prototype scripts listed in §8. It needs only numpy, Pillow and pyarrow. Unit tests can use synthetic images for `libpng_grey` and the bicubic, so no network is needed.
- **Order of routes:**
  1. U-MRG-6K swap (136 items, one 262 MB file);
  2. UniBiomed range-fetch for fundus and pathology (64 images, about 80 MB including zip directories);
  3. Mendeley range-fetch for the SICAPv2 tile (4.7 MB, mostly the zip directory);
  4. optionally, the gated BiomedParseData for G1020.
- **Effort:** about one day including tests. Run time is minutes on the Mac.
- **Use in the paper (the secondary colour analysis in `paper_skeleton.md` S8):**
  - Score the colour-trained baselines (MedPLIB, LISA, BiomedParse, UniBiomed, Citrus-V) on the official grey images and on the colour-restored images, over the 351 restorable items, or the 167 on the shared strict clean subset.
  - Report the per-model Dice change. MedReasoner, which was trained on grey, stays on grey for the main results.
  - Because the masks and geometry are unchanged, the GT, the corrected boxes and the calibration splits carry over as they are.

---

## 8. How this was checked

**Scripts.** These are in the session scratchpad, `/private/tmp/claude-501/-Users-yamanalrifai/45c5415f-bd3f-4df1-86cd-1f5f57bff0c3/scratchpad/build/colour-restoration/scripts/`. That location is temporary; port them (§7) to keep them.

| Script | Purpose |
|---|---|
| `zipfetch.py` | Fetch selected members of a remote zip (zip64-aware) by HTTP range requests. `--curl` uses the system trust store. |
| `umrg_extract.py` | Extract U-MRG images from the raw parquet as 8-bit grey; checks R = G = B. |
| `resamplers.py` | NumPy resamplers (PIL-style antialiased, OpenCV-style), `libpng_rgb_to_gray_u8`, and the OpenCV 8-bit fixed-point cubic emulation. |
| `verify.py` | Forward model, per-pair check against U-MRG, restored-colour writer. |
| `two_stage.py`, `compare.py`, `diag*.py` | Pipeline search over geometry, filter, luma and order. |
| `map_sources.py`, `full_pairs.py` | Item → source-file manifest; full-verification pairs. |
| `cmp_6k.py` | U-MRG-6K colour vs our restoration and vs the 14K grey. |
| `overlay.py` | Restored colour with the released mask contour (visual alignment check). |

**Outputs** (same scratchpad, `…/colour-restoration/out/`):
- `source_map.json`: item → route and member;
- `verify_full.json`: 289 items;
- `cmp_6k.json`: 136 items;
- `overlay_sheet.jpg` and `contact_restored_bp.jpg`.

**Downloads.** About 177 MB were fetched by range requests:
- UniBiomed: fundus and pathology test images for all items, plus a few each for the endoscopy, dermoscopy, US, OCT and mammography check, plus zip directories;
- Kvasir: 1 MB;
- ISIC 2018 test: 4 images, 17 MB;
- SICAPv2: 4.7 MB.

About 4 MB more were direct downloads: 3 ISIC archive images and the 20 CVC frames from the community mirror. `DRIVE.zip` and the U-MRG-6K parquet were already local from earlier checks. Nothing was installed and no downloaded code was run.

**Not checked:**
- G1020 and PolypGen through gated BiomedParseData;
- PH2 originals (site unreachable);
- EndoVis provenance;
- the U-MRG train images;
- the exact library behind the 840 bicubic.

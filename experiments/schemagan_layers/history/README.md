# History: development scripts (NOT the current method)

These scripts were written only during development to try alternatives. The method is the package module
`d_series_parser.schemagan_layers` (run on the test sections by `run_method.py` one folder up). The scripts are kept for reproducibility and as building blocks for other methods. They
are not maintained together with the method, and some still work in pixel units (1 px = 1 m).

Scripts are grouped by the method step they belong to. Their output goes to the folder of the same name under
`local_data/history/`, where each folder has a `README.txt` (STATUS / WHAT / RESULT / DECISION / OLD NAME).
Run a script from any directory: `python history\<script>.py`.

| Script | Status | What | Old name |
|---|---|---|---|
| **Step 1: segmentation** | | | |
| `step1_segmentation_options.py` | rejected, except region merging | First comparison: pixel classes, classify-first, region merging, Ward, Felzenszwalb, GMM | `compare_segmentation.py` |
| `step1_options_with_classes.py` | rejected, except region merging | The same options coloured by Robertson class (the "vote" figures) | `vote.py` |
| `step1_two_stage_first_try.py` | replaced | First "segment → class → clean up" test; replaced by the clean-up in `segmentation.segment` | `two_stage.py` |
| `step1_options_explained.py` | figures | Step-by-step figures of classify-first, region merging and Ward | `method_figs.py` |
| `step1_hard_class_barrier.py` | rejected | Hard class barrier (old E2): keeps lenses, 15–27 layers | `e2.py` |
| `step1_soft_barrier_variants.py` | **adopted** (B-coarse) | Smoothing + soft barrier variants. B-coarse is the method's segmentation. Also `segment_variant()` for the other history scripts | `b_variants.py` (+ parts of `layers_lib.py`) |
| `step1_sublayer_statistics.py` | rejected; statistics adopted | Are there hidden same-class sub-layers? No | `a_stats.py` |
| `step1_sublayer_resegmentation.py` | rejected | Every layer re-segmented on its own | `a_hidden.py` |
| **Step 2: ground surface** | | | |
| `step2_stair_step_diagnosis.py` | diagnosis | Why the v2 top surface had 90° stair steps | `surface_diag.py` |
| `step2_synthetic_surface.py` | not used (fallback) | Ramps / Gaussian surface from the mask staircase | `surface_proposal.py` |
| `step2_ahn_vs_mask.py` | **adopted** (v3) | AHN profile vs mask: real pixel size, exact reproduction | `ahn_compare.py` |
| **Step 3: simplification** | | | |
| `step3_tolerance_comparison.py` | **adopted** (0.6 m) | Simplification at 0.3 / 0.6 / 1.2 m | (part of `pipeline_e.py`) |
| `step3_chaikin_smoothing.py` | rejected | Rounded boundaries (Chaikin / raster blur): artificial, no FoS effect | `c_smoothing.py` |
| **Step 4: D-Stability** | | | |
| `step4_geometry_trials.py` | lessons adopted | Which geometries D-Stability accepts | `dstab_trials.py` |
| `step4_closing_edge_investigation.py` | fix adopted | Shared closing edge ignored while slicing → `d_series_parser.schemagan_layers.dstability.dstab_rings` | `fos_investigation.py` |

## Earlier versions of the method

| Version | What changed | Output folder (`local_data/history/earlier_versions/`) | Old name |
|---|---|---|---|
| v1 | Region merging at IC contrast 0.3, pixel scale | `v1_region_merging_pixel_scale` | `pipeline_E` (option E) |
| v2 | + smoothing + soft class barrier, pixel scale | `v2_smoothing_soft_barrier_pixel_scale` | `pipeline_Bcoarse` (B-coarse) |
| v3 | + real scale + AHN surface (current, `run_method.py`) | `local_data/method/` | `pipeline_Bcoarse_AHN` |

The code for v1 and v2 predates the first commit. Only their outputs remain.

## Old names

| Old | Meaning | Now |
|---|---|---|
| option A | SchemaGAN IC input | – |
| option B | pixel classes | step 1 alternative |
| option C | classify first + 3×3 majority filter | step 1 alternative |
| option D / E | region merging at IC contrast 0.2 / 0.3 | E = method v1 |
| option E2 | region merging + hard class barrier | `step1_hard_class_barrier` |
| option F | Ward clustering | step 1 alternative |
| B-coarse | smoothing + soft class barrier, min layer 120 px | the method's segmentation |
| Part A / B / C / D | sub-layer statistics / soft barrier variants / boundary smoothing / top surface | `step1_sublayer_*` / `step1_soft_barrier_variants` / `step3_chaikin_smoothing` / `step2_*` |

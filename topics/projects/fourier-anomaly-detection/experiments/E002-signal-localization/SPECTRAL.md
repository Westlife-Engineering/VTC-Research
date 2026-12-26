# Q01–Q15 and Q24 implementation

The operator definitions follow [the E002 plan](PLAN.md#ops). `signalops/spectral.py` accepts FP32 CHW RGB in [0,1] and returns one FP32 HW response per requested ID. Q24 accepts the same-resolution decoded RGB PIL image. The tensor-only entry point for Q24 rounds to RGB8 before both filtering and scoring. All coordinates, filter scales and response maps use the current resolution tier.

## Discrete conventions

- Mirror extension reflects about the first and last pixel centers without repeating the endpoint. Repeated reflection handles axes shorter than a filter's support. Singleton axes repeat their single value. A separable Gaussian samples through the largest integer offset inside 3σ on each axis and has unit sum.
- Sobel uses signed x and y derivative kernels with L2 norm 1. Laplacian uses the four-neighbor kernel divided by √20. Box standard deviation uses population variance. DoG is the σ blur minus the 2σ blur.
- The full-image DFT uses orthonormal normalization, removes the input mean and reflects 32 pixels on each side. Q08's mask RMS uses both sides of the spectrum. The high band includes the attainable Nyquist corner. The low control excludes DC. Every band has support after padding even on a 1×1 image.
- Q09's DCT uses the orthonormal DCT-II basis with the row frequencies indexed from 0. Its high-energy cutoff is u+v ≥ w/2. Both energy controls use the same windows and overlap averaging as the ratio. Q09 and Q15 anchor windows at the top left and pad on the right and bottom to the first full window covering each last pixel.
- Q10 uses a stationary Haar transform. Each level computes three 2×2 unit-L2 detail filters and a lowpass with coefficient 1/2 at each tap. The second level uses the first level's lowpass and a tap separation of two pixels. Responses are anchored at each filter's top-left sample, with sufficient input extension for both levels. Direction channels are horizontal derivative, vertical derivative and diagonal derivative. The direction ablation averages absolute details at each level.
- Q11 and Q12 share the squared, Gaussian-smoothed inverse of the original spectrum. Both treatments suppress bins whose magnitude is at most 1e−6. Q12's periodic mean includes negative frequencies when evaluating bins next to DC or Nyquist. Q13 applies the Riesz transform to each signed DoG map. It preserves the sign of the even component and zeros the x and y Nyquist lines for their respective Riesz components.
- Q14 evaluates an isotropic Gaussian envelope on a square support using integer offsets within 3σ along each axis. Each complex kernel uses zero mean and unit complex L2 norm. FFT linear convolution implements the separable real and imaginary factors and the sampled kernel mean correction. Its crop matches spatial reflection, and complex correlation and convolution yield identical magnitude for the paired even and odd filters. Local deviation takes the absolute difference between amplitude and its σ=16 local mean. The direction mechanism averages amplitudes before computing local deviation.
- Q15 uses symmetric separable Hann, subtracts the arithmetic mean before applying the window and restores both sides of the spectrum with conjugate weights. Zero total power across the three bands marks a window without signal. These windows are included with zero power in the full-grid means, moments and overlap averages. The reported band choices use indices 1–3 from lowest to highest and select the lowest band on ties.
- Q24 uses the original RGB8 source for both filters and independently rounds each half-size dimension up at .5. PIL BICUBIC is used for both resize operations.

## Response IDs

| Base | Mechanism comparisons | Channels and parameter IDs |
|---|---|---|
| Q04 | | `Q04_s1`, `Q04_s2`, `Q04_s4`, `Q04_s8`, `Q04_s16`. Q04 uses σ=3. |
| Q05 | | `Q05_s1`, `Q05_s3`, `Q05_s8`. |
| Q08 | `Q08_b1`, `Q08_b2`, `Q08_b3`, `Q08_union`, `Q08_low` | The three band channels also serve as individual mechanism responses. |
| Q09 | `Q09_high`, `Q09_non_dc` | `Q09_w8`, `Q09_w32`, `Q09_w64`. Q09 uses w=16. |
| Q10 | `Q10_avg_direction` | `Q10_l{1,2}_d{1,2,3}`. |
| Q11, Q12 | `Q11_original`, `Q12_original` | Both IDs return the same original-spectrum control. |
| Q13 | `Q13_amplitude` | |
| Q14 | `Q14_avg_direction` | `Q14_l{4,8,16}` and `Q14_l{4,8,16}_d{1..6}`. `Q14_extended` adds 32 and 64 to the per-pixel maximum and has corresponding wavelength and direction channels. |
| Q15 | `Q15_mean`, `Q15_b1`, `Q15_b2`, `Q15_b3` | `Q15_w{16,64,128}` and `Q15_w{16,64,128}_mean`. Q15 uses w=32. |

`Spectral.meta` records invalid Q08 bands and per-window-size Q15 choices, counts of invalid windows and counts of all windows. Q15 band selection frequencies can be aggregated from the per-image choices independently of scores and labels.

## Synthetic verification

`tests/test_spectral.py` checks constant maps, one-pixel axes, odd and rectangular shapes, repeatability and agreement of single requests with the full set. Independent computations check full-spectrum FFT inverses and responses, filter band membership, DCT and Haar energy, Hann normalization with both spectral sides, a dense spatial Gabor reference, orientation response, an impulse at a corner and the nondegenerate M-tier Q24 resize. The independent spatial Gabor reference computes its summation in FP64 so it does not accumulate FP32 convolution error over the largest support. The operator implementation remains FP32.

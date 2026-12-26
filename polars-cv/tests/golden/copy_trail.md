| Pipeline | Memory, in images | Made in | Kind | For |
|---|---:|---|---|---|
| jpeg → tensor | 1.00 | decode: zune_jpeg | output | the decoded pixels, and what the codec works in |
| png → tensor | 1.00 | decode: interop::image | output | the decoded pixels, and what the codec works in |
| png → tensor | 0.44 | decode: png | output | the decoded pixels, and what the codec works in |
| webp → tensor | 1.00 | decode: interop::image | output | the decoded pixels, and what the codec works in |
| webp → tensor | 1.33 | decode: image_webp | output | the decoded pixels, and what the codec works in |
| tiff → tensor | 1.00 | decode: interop::tiff | output | the decoded pixels, and what the codec works in |
| blob → tensor | 0 | | | |
| array → tensor | 0 | | | |
| list → tensor | 0 | | | |
| blob → invert → tensor | 1.00 | step: core::kernels::elementwise | output | the op's new pixels |
| blob → invert → array | 1.00 | column: graph::encode | format | the column, which holds all rows in one piece |
| blob → invert → array | 1.00 | step: core::kernels::elementwise | output | the op's new pixels |
| blob → invert → list | 1.00 | step: core::kernels::elementwise | output | the op's new pixels |
| blob → invert → list | 1.00 | column: graph::encode | format | the column, which holds all rows in one piece |
| blob → invert → list | 2.67 | column: graph::encode | format | the column, which holds all rows in one piece |
| blob → invert → blob | 1.00 | step: core::kernels::elementwise | output | the op's new pixels |
| blob → invert → blob | 1.00 | encode: core::buffer | format | a blob: its header and the pixels in one piece |
| blob → invert → png | 1.00 | step: core::kernels::elementwise | output | the op's new pixels |
| blob → invert → png | 0.45 | encode: fdeflate | codec | what the encoder works in, and the file as it grows |
| blob → invert → png | 0.38 | encode: png | codec | what the encoder works in, and the file as it grows |
| blob → invert → png | 0.75 | encode: png | codec | what the encoder works in, and the file as it grows |
| blob → invert → jpeg | 1.00 | step: core::kernels::elementwise | output | the op's new pixels |
| blob → invert → webp | 1.00 | step: core::kernels::elementwise | output | the op's new pixels |
| blob → invert → webp | 1.33 | encode: image_webp | codec | what the encoder works in, and the file as it grows |
| blob → invert → tiff | 1.00 | step: core::kernels::elementwise | output | the op's new pixels |
| blob → invert → tiff | 1.00 | encode: interop::tiff | codec | differences of neighbours, which compress better |
| jpeg → normalise → planes → array | 4.00 | column: graph::encode | format | the column, which holds all rows in one piece |
| jpeg → normalise → planes → array | 1.00 | decode: zune_jpeg | output | the decoded pixels, and what the codec works in |
| jpeg → normalise → planes → array | 4.00 | step: core::kernels::elementwise | output | the op's new pixels |
| jpeg → normalise → planes → tensor | 1.00 | decode: zune_jpeg | output | the decoded pixels, and what the codec works in |
| jpeg → normalise → planes → tensor | 4.00 | step: core::kernels::elementwise | output | the op's new pixels |
| blob → planes → blob | 1.00 | encode: core::buffer | format | a blob: its header and the pixels in one piece |
| jpeg → crop → tensor | 0.98 | decode: zune_jpeg | output | the decoded pixels, and what the codec works in |
| jpeg → flip → tensor | 1.00 | decode: zune_jpeg | output | the decoded pixels, and what the codec works in |
| jpeg → resize → tensor | 1.00 | decode: zune_jpeg | output | the decoded pixels, and what the codec works in |
| jpeg → resize → tensor | 0.97 | step: core::kernels::resize | output | the op's new pixels |
| jpeg → grayscale → tensor | 1.00 | decode: zune_jpeg | output | the decoded pixels, and what the codec works in |
| jpeg → grayscale → tensor | 0.33 | step: core::kernels::pixel::grayscale_strided | output | the op's new pixels |
| jpeg → blur → tensor | 1.00 | decode: zune_jpeg | output | the decoded pixels, and what the codec works in |
| jpeg → blur → tensor | 1.00 | step: core::kernels::blur | output | the op's new pixels |
| jpeg → rotate → tensor | 1.00 | decode: zune_jpeg | output | the decoded pixels, and what the codec works in |
| jpeg → rotate → tensor | 1.00 | step: core::kernels::warp | output | the op's new pixels |
| jpeg → flip → blur → tensor | 1.00 | decode: zune_jpeg | output | the decoded pixels, and what the codec works in |
| jpeg → flip → blur → tensor | 1.00 | step: core::buffer | layout | a flipped image, packed for an op that reads whole rows |
| jpeg → flip → blur → tensor | 1.00 | step: core::kernels::blur | output | the op's new pixels |
| jpeg → flip → rotate → tensor | 1.00 | decode: zune_jpeg | output | the decoded pixels, and what the codec works in |
| jpeg → flip → rotate → tensor | 1.00 | step: core::buffer | layout | a flipped image, packed for an op that reads whole rows |
| jpeg → flip → rotate → tensor | 1.00 | step: core::kernels::warp | output | the op's new pixels |
| jpeg → blur → normalise → tensor | 1.00 | decode: zune_jpeg | output | the decoded pixels, and what the codec works in |
| jpeg → blur → normalise → tensor | 1.00 | step: core::kernels::blur | output | the op's new pixels |
| jpeg → blur → normalise → tensor | 4.00 | step: core::kernels::elementwise | output | the op's new pixels |
| jpeg → normalise → invert → tensor | 1.00 | decode: zune_jpeg | output | the decoded pixels, and what the codec works in |
| jpeg → normalise → invert → tensor | 4.00 | step: core::kernels::elementwise | output | the op's new pixels |
| jpeg → erode → dilate → tensor | 1.00 | decode: zune_jpeg | output | the decoded pixels, and what the codec works in |
| jpeg → erode → dilate → tensor | 1.00 | step: core::kernels::morph | output | the op's new pixels |
| jpeg → erode → dilate → tensor | 1.00 | step: core::kernels::morph | output | the op's new pixels |

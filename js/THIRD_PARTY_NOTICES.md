# Third-party notices

## Original model and implementation: Music X Lab, MIT

Keep the repository-root `LICENSE` (the complete original MIT grant and copyright
notice) alongside the copied JS runtime. The source-copy instructions and consumer
preparation helper preserve it with this notice file.

## Native hybrid CQT orchestration: librosa 0.11.0, ISC

`cqt.js` reproduces algorithmic orchestration from librosa. The universal
DSP plans are generated with exact native helpers, not extracted learned weights.
Primary source: https://librosa.org/doc/0.11.0/_modules/librosa/core/constantq.html
Primary license: https://github.com/librosa/librosa/blob/0.11.0/LICENSE.md

## ISC License

Copyright (c) 2013--2023, librosa development team.

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

## FFT implementation: MIT


Only `fft` is imported from `spectral.js`, copied unchanged from the
DDC probe, originally extracted from audiorective commit
`399872077ae2800f98a53885e8662cb24c38da12`:
https://github.com/rytho-ai/audiorective/tree/399872077ae2800f98a53885e8662cb24c38da12/packages/analysis/src

Copyright (c) 2026 audiorective

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Soxr component

`soxr.js` reuses the original verified resampling implementation's explicit C-API bridge. The
external author WASM and loader are not vendored in this JS source directory. Wrapper source
is Guillaume Besson's `wasm-audio-resampler@2.0.0`, MIT. Compiled libsoxr is
separately LGPL-2.1-or-later. See `LICENSE.soxr`, `COPYING.LESSER` and the pinned
WASM SHA-256 `8ba2dbc5fcb132feb603ef0393b9bee4dba8bf7d5ce45ed6da21ec119586b207`.
Primary wrapper: https://github.com/geekuillaume/wasm-audio-resampler
Primary libsoxr license: https://github.com/chirlu/soxr/blob/master/LICENCE
No binary redistribution, new hosting or licensing grant occurs here.


# Tuning component notices

The estimator is a port of the librosa 0.11.0 tuning/piptrack algorithm; no model weights are included.
Primary source: https://librosa.org/doc/0.11.0/_modules/librosa/core/pitch.html

## ISC License

Copyright (c) 2013--2023, librosa development team.

Permission to use, copy, modify, and/or distribute this software for any
purpose with or without fee is hereby granted, provided that the above
copyright notice and this permission notice appear in all copies.

THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES
WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR
ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES
WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS, WHETHER IN AN
ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION, ARISING OUT OF
OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THIS SOFTWARE.

## FFT implementation: MIT

`fft` and `windowFunction` are imported from byte-identical `spectral.mjs`, copied unchanged from the
DDC probe, originally extracted from audiorective commit
`399872077ae2800f98a53885e8662cb24c38da12`:
https://github.com/rytho-ai/audiorective/tree/399872077ae2800f98a53885e8662cb24c38da12/packages/analysis/src

Copyright (c) 2026 audiorective

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

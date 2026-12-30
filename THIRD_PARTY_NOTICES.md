# Third-party notices

This repository contains code and text derived from [OpenRCA](https://github.com/microsoft/OpenRCA)
(Copyright (c) Microsoft Corporation, MIT License):

| File here | Origin in OpenRCA | Change |
|---|---|---|
| `basil/evaluation/openrca.py` (`evaluate`) | `main/evaluate.py` | reformatted only |
| `configs/candidates/*.txt` | `rca/baseline/rca_agent/prompt/basic_prompt_{Bank,Telecom,Market}.py` (`cand`) | extracted to text files |
| `basil/llm.py` | `rca/api_router.py` | rewritten; the call and retry structure is derived from it |

The OpenRCA telemetry dataset is not included. `evidence_index/` contains aggregates derived from it, including one sample
message per log template; the terms of the dataset apply to them.

## OpenRCA license

    MIT License

    Copyright (c) Microsoft Corporation.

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
    SOFTWARE

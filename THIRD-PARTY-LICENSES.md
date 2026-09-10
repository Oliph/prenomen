# Third-party licences

Prenomen itself is distributed under the **MIT License** (see `LICENSE`).
This file lists every third-party package Prenomen depends on, the licence each
one is distributed under, and whether that licence is compatible with MIT and
with GPLv3.

Versions are the set resolved in `.venv` on 2026-09-21 (Python 3.14). Licence
strings are taken from each distribution's own installed metadata
(`License-Expression`, `License`, or Trove classifier), verified against the
`LICENSE` file shipped in the wheel where the metadata was ambiguous.

## Summary

**Every dependency, required and optional, is under a permissive licence.**
There is no copyleft (GPL, LGPL, AGPL, MPL, EPL) anywhere in the dependency
tree. Consequences:

- **MIT — compatible.** Prenomen can stay MIT-licensed. No dependency imposes a
  licence on the combined work.
- **GPLv3 — compatible.** Every licence below is one-way compatible with
  GPLv3, so a downstream work combining Prenomen with GPLv3 code may be
  distributed under GPLv3.
- **GPLv2 — *not* compatible.** Apache-2.0 (the `openai` client) is incompatible
  with GPLv2, which lacks the patent and indemnification provisions Apache-2.0
  requires. GPLv2-*or-later* is fine, because it can be taken as GPLv3.

The obligations that do apply are attribution ones: retain each copyright
notice and licence text when redistributing (all licences below), and retain
the `NOTICE` file for Apache-2.0 works if you redistribute them (`openai` does
not ship one).

## Required runtime dependencies

Direct dependencies as declared in `pyproject.toml`, plus their full transitive
closure.

| Package | Version | Licence | Required by |
|---|---|---|---|
| annotated-types | 0.8.0 | MIT | pydantic |
| anyio | 4.15.1 | MIT | openai, httpx2 |
| h11 | 0.16.0 | MIT | httpcore2 |
| httpcore2 | 2.12.0 | BSD-3-Clause | httpx2 |
| httpx2 | 2.12.0 | BSD-3-Clause | openai |
| idna | 3.19 | BSD-3-Clause | anyio, httpx2 |
| jinja2 | 3.1.6 | BSD-3-Clause | **direct** |
| jiter | 0.16.0 | MIT | openai |
| markupsafe | 3.0.3 | BSD-3-Clause | jinja2 |
| numpy | 2.5.3 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | pandas |
| openai | 3.10.0 | Apache-2.0 | **direct** |
| pandas | 3.0.5 | BSD-3-Clause | **direct** |
| pydantic | 2.13.5 | MIT | **direct** |
| pydantic-core | 2.46.5 | MIT | pydantic |
| python-dateutil | 2.9.0.post0 | Apache-2.0 AND BSD-3-Clause (dual) | pandas |
| pyyaml | 6.0.3 | MIT | **direct** |
| six | 1.17.0 | MIT | python-dateutil |
| sniffio | 1.3.1 | MIT OR Apache-2.0 (choice) | openai |
| truststore | 0.10.4 | MIT | httpx2, httpcore2 |
| typing-extensions | 4.16.0 | PSF-2.0 | openai, pydantic, anyio |
| typing-inspection | 0.4.4 | MIT | pydantic |

Licence breakdown: MIT 10, BSD-3-Clause 6, Apache-2.0 1, dual-licensed 2,
PSF-2.0 1, multi-licence aggregate 1.

Notes on the non-obvious entries:

- **numpy** is a BSD-3-Clause project that vendors several permissively
  licensed C components (libdivide, highway, dragon4, pocketfft, the random
  bitgenerators, LAPACK-lite), hence the compound expression. Every component
  licence is permissive and GPLv3-compatible. See
  `numpy-2.5.3.dist-info/licenses/` for the individual texts.
- **python-dateutil** ships one `LICENSE` containing both texts, ending with
  "The above BSD License Applies to all code, even that also covered by Apache
  2.0." The BSD-3-Clause terms therefore cover the whole package; the Apache-2.0
  grant is additional.
- **sniffio** is offered under MIT *or* Apache-2.0; take MIT to keep the
  obligation set uniform and avoid the Apache-2.0/GPLv2 problem entirely.
- **typing-extensions** uses the Python Software Foundation License 2.0, which
  the FSF classifies as a permissive, GPL-compatible free software licence.
- **openai** is the Apache-2.0-licensed client library. The licence covers the
  client code only — use of the OpenAI *API service* is governed by OpenAI's
  terms of service, which is a contractual matter, not a licence-compatibility
  one.

## Optional dependencies

### `dev` extra — test suite

| Package | Version | Licence | Required by |
|---|---|---|---|
| iniconfig | 2.3.0 | MIT | pytest |
| packaging | 26.3 | Apache-2.0 OR BSD-2-Clause (choice) | pytest |
| pluggy | 1.6.0 | MIT | pytest |
| pygments | 2.21.0 | BSD-2-Clause | pytest |
| pytest | 9.1.1 | MIT | **direct (extra)** |

Test-only dependencies are not linked into or distributed with the package, so
they impose no obligation on downstream redistribution in any case.

## Build dependency

| Package | Licence |
|---|---|
| hatchling | MIT |

Build backends do not become part of the distributed artifact.

## Name-gender dictionaries (data, not code)

The dictionaries are **not redistributed** with Prenomen. `data/` is
gitignored, and `prenomen-dicts get` downloads each dataset directly from
Harvard Dataverse at install time. All four are public deposits under
**CC0 1.0 Universal** (public domain dedication), which imposes no conditions
and is compatible with both MIT and GPLv3.

| Dataset | File | Licence | DOI |
|---|---|---|---|
| WGND 2.0 (Raffo 2021) | `wgnd_2_0_name-gender-code.csv` | CC0 1.0 | [10.7910/DVN/MSEGSJ](https://doi.org/10.7910/DVN/MSEGSJ) |
| Chinese Pinyin gender | `PinyinGender.txt` | CC0 1.0 | [10.7910/DVN/UAARYY](https://doi.org/10.7910/DVN/UAARYY) |
| Chinese character gender | `CnGender.txt` | CC0 1.0 | [10.7910/DVN/UAARYY](https://doi.org/10.7910/DVN/UAARYY) |
| naampy (Sood & Laohaprapanon 2021) | `in_rolls_state_year_fn_naampy_x100.csv.gz` | CC0 1.0 | [10.7910/DVN/WZGJBM](https://doi.org/10.7910/DVN/WZGJBM) |

CC0 waives the attribution requirement, but **scholarly citation is still
expected**. Cite the datasets you actually used in any publication; the full
citations are recorded in `src/prenomen/dictionaries.py` and printed by
`prenomen-dicts list`.

## Reproducing this list

```bash
.venv/bin/python -c "
import importlib.metadata as md
for d in sorted(md.distributions(), key=lambda d: d.metadata['Name'].lower()):
    m = d.metadata
    print(m['Name'], d.version,
          m.get('License-Expression') or m['License'] or
          [c for c in m.get_all('Classifier') or [] if c.startswith('License')])
"
```

Note that `.venv` may contain packages beyond this list (for example
matplotlib, scipy, pillow) that were installed for ad-hoc analysis and are not
dependencies of Prenomen. The tables above are the dependency closure computed
from `pyproject.toml`, not an inventory of the virtualenv.

# Vale styles

Two kinds of Vale style lint the hhemt documentation.

The rules that hhemt shares with the other packages of its ecosystem form the style `HhText`. Their home is the public repository [hh-text-style](https://github.com/lassiterdc/hh-text-style). This repository keeps no copy of them. To propose a change to a shared rule, open an issue in that repository.

The rules for the subject, terms, and names of hhemt live under `.vale/styles/`.

| Style | Home | What it enforces |
| --- | --- | --- |
| `HhText` | shared | The banned phrases, label and signpost patterns, link text, sentence and paragraph length, and text that addresses an AI assistant. |
| `HhemtDocs` | here | The Linux wording rules and the release number rule. |
| `HhemtQuality` | here | Heading case, the install folder rule, spelling with its word list, and the terms of hhemt. |
| `HhemtContributing` | here | The extra rules that apply only to `docs/contributing.md`. |

`.vale.ini` at the repository root selects the styles for each page. To check the pages, run this from the repository root:

```bash
python scripts/check_vale.py
```

Each run downloads the newest shared rules and prints their commit, so the check needs the network. The run fails when the download fails. A change of a shared rule can make a page fail that did not change. Vale started by hand with `.vale.ini` alone fails, because `HhText` is not under `.vale/styles/`.

The script fails on any alert. Vale itself exits 0 on a warning, and the rules of hhemt have warning level.

To change a rule of hhemt, edit the file here and run the script in the same commit, so the pages and the rule stay in step.

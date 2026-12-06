# Q&A (FAQ)

<p align="center">
  <img src="faq_host.jpg" alt="Nihilux / Aha" width="220" style="border-radius: 14px;" /><br />
  <sub><em>Image: Nihilux / Aha from Honkai: Star Rail</em></sub>
</p>

Ah, hm... so you actually clicked on the Q&A? Well, alright then, sit down..., take a breath..., and let's go through whatever you're wondering about **Loomy 2 (`luminamoon`)**. No stiff corporate speeches, promise...

*(Looking for setup, `AutoTune`, `execution="auto"`, `fsdp_sync`, `HashPinFilter`, or troubleshooting answers instead? Head over to the [Technical Q&A](technical/README.md).)*

---

## About, Funding & License

### Who is behind `luminamoon` / `Loomy 2`?
Hmm... how do I even say this? Just a bored developer from Indonesia who woke up one day and randomly decided to build something that, honestly, nobody might ever even care about... It's developed under the persona **Silver Moon (`@cloverxion`)**, with **Loomy (`@loomi-id`)** handling pull request reviews and merges, and it belongs to the **`cloverx-id` (Lumina Moon)** organization.

Oh, and please don't get the wrong idea, okay? This is *not* some grand official foundation like PyTorch or anything like that. Still, if this little organization somehow sticks around into the future and people end up contributing, every single contributor will be written down and properly credited.

### How is this project funded?
*Wait... funding...?* Haha, none so far. Literally zero... Everything is completely self-funded. Honestly, I'm not even sure this project deserves funding in the first place, let alone a shiny sponsor banner.

### What if I want to support, sponsor, or reach out?
Ehh, I haven't even thought that far ahead yet... No donation buttons, no sponsor tiers, nothing fancy like that. Still, if you have something to ask, a quick thank-you note, or even a little love message about this project, go ahead and send an email to [`leafmoon.idn@gmail.com`](mailto:leafmoon.idn@gmail.com)...

### Will it stay open-source?
Of course! Why lock it up when the whole point is letting people poke around inside it? The repository is completely open-source under the [Apache-2.0 License](../../LICENSE). It's an open repo, honestly, go ahead and fork it every single day if that makes you happy...

---

## Architecture & Adoption

### Why put an optimizer, neural layers, and a data engine in one repo?
Ugh, building them in separate repositories was just *way* too tiring... Opening this tab, switching to that repo, chasing commits back and forth across three windows... yeah, no thanks. Putting everything under one roof simply makes life so much easier.

### Do I have to use everything together?
Oh, please don't... Nobody is forcing you to swallow the entire stack in one gulp. Just pick the one piece you actually need, like `LuminaV` on its own, `luminamoon.data` on its own, or whichever `luminamoon.nn` block fits your setup. Don't overdo it, okay? Too much of anything is rarely a good thing anyway...

### When should I *not* use `luminamoon`?
Simple: whenever you don't trust it... Really, there's no prize for forcing a new library into a high-stakes run if you're going to sit there nervously staring at the loss curve. If sticking to `AdamW` and standard PyTorch layers lets you sleep peacefully at night, please use those instead.

---

## Hardware, Releases & Citations

### What hardware has it been tested on?
Let's see... trying to remember the exact list here:

- **Before `2.0` (`1.x`):** tested on NVIDIA **G4 (Blackwell)**, **A100**, **L4**, and **T4** GPUs.
- **`2.0.0`:** tested on NVIDIA **2x T4** and **L4** GPUs (alongside Linux, Windows, and macOS CPU CI).

And what about bigger multi-node clusters? Haha, no... where on earth would I even get the money to rent a cluster that expensive? Maybe someday, if luck is feeling generous...

### How stable is `2.0.0`, and why is `luminamoon.experimental` there?
Starting with `2.0.0`, the public API across `LuminaV`, `luminamoon.nn`, `luminamoon.data`, and `luminamoon.cli` follows our `2.x` compatibility policy (`5–8` minor releases with a `DeprecationWarning` before any removal).

As for `luminamoon.experimental`, it stays separate from the main modules, and it ships alongside the current releases mostly so testing is easier and faster without messing up the core API.

### Is there a paper, and how do I cite this repo?
Maybe someday in the future, who knows...? Writing a proper paper takes time, and right now there's no published paper yet. If you'd like to cite the repository anyway, grab the BibTeX in [`README.md`](../../README.md) or visit Zenodo at [`10.5281/zenodo.23973325`](https://doi.org/10.5281/zenodo.23973325). You can pick either the concept DOI or the exact release DOI you used.

---

## Privacy, Security & Community

### Does `luminamoon` collect telemetry or send data out?
Nope! Not a single byte leaves your machine, it's purely local, zero telemetry, zero hidden tracking...

Now, just to be completely upfront so nobody gets surprised: the **online GitHub Pages documentation site** (`cloverx-id.github.io/luminamoon`) does have a Google Analytics tracker (`zensical.toml`). The `luminamoon` package itself, whether you install it from PyPI or build it straight from GitHub, doesn't collect any data at all.

### How can I contribute, report bugs, or report security issues?
Well, if you're hoping to drop by and say hi, here's where everything lives:

- **Public PR contributions:** not open to the public right now, sorry...
- **Bug reports:** open a [GitHub Issue](https://github.com/cloverx-id/luminamoon/issues) so we can actually track and fix it.
- **Questions & ideas:** drop by the [Discussions](https://github.com/cloverx-id/luminamoon/discussions) tab and chat.
- **Security issues:** check [`SECURITY.md`](../../SECURITY.md) (Private Vulnerability Reporting or email [`leafmoon.idn@gmail.com`](mailto:leafmoon.idn@gmail.com)).

---

Ready for the actual knobs, code snippets, and troubleshooting cards? Hop over to the [Technical Q&A](technical/README.md) whenever you're ready...

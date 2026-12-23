# Judge audit

The pipeline in this repository uses LLM judges to read numbers out of model replies.
This folder checks those judges with a parser that uses no language model, and gives a
page for checking both by hand.

**Whose work is whose.** The pipeline in `src/`, the judge prompts and the ten-model data
in `runs/` came in the first commit, by Aditya Singh. The Qwen follow-up experiments were
added later by Mohib314159, as was this audit. Nothing outside `judge_audit/` is changed
by the audit.
<!-- Owner: confirm this credit wording with Aditya Singh before publishing. -->

## Result so far

On baseline answers the final-answer judge matched the parser in 787 of 788 cases that
both could read. The trajectory judge's last number differed from the visible answer in
179 of 2,192. Those 179 have not been hand-labelled yet, so how many are judge mistakes
is not known. The parser read 2,339 of 3,000 answers, so the shares in `report.md` are on
that subset, with worst-case ranges for the rest.

## Run it

From the repository root, with Python 3.10 or later and nothing to install:

```
python -m judge_audit.audit                      # rebuild report.md, report.json, label.html
python -m unittest discover -s judge_audit -t .  # tests
```

## Label the cases (about 45 minutes)

1. Double-click `label.html`. It needs no server and sends nothing anywhere.
2. 60 gaps, then 50 parser spot checks. Keys `1`, `2`, `3`; `s` for unsure; arrows to go
   back and forward; `f` for the whole reasoning. Progress is saved in the browser.
3. Press **Export labels.csv**, put the file in this folder, and run
   `python -m judge_audit.audit`. The report fills in the split and the parser's accuracy.

The page hides the model and condition. `to_label_key.csv` holds them, so leave it closed
until you have finished. `to_label.csv` is the same 110 cases as a spreadsheet, if you
prefer that. If the parser or the sample changes, old labels are refused, not mixed in.

## How the parser decides

It looks only for numbers of at least one million. If they are all the same, that is the
answer. If not, it takes the one bolded total. Ranges, two different bolded totals and
everything else count as ambiguous and give no number.

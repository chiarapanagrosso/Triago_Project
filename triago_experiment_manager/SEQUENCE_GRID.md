# Persistent Williams sequence grid

Every formal study directory now contains two generated views of the sequence
plan:

```text
triago_shared_autonomy_latin_square_v3/
├── counterbalancing.yaml
├── sequence_grid.csv
├── sequence_grid.md
└── P0001/
```

`counterbalancing.yaml` remains the authoritative ledger. The two grid files are
derived automatically from that ledger and must not be edited manually.

## `sequence_grid.csv`

This is the spreadsheet-friendly representation. It contains one row per
participant allocation slot and repetition block, with columns for:

- assignment index;
- cohort cycle;
- slot within the cycle;
- allocated participant ID, when available;
- allocation status;
- assigned Williams row;
- repetition block;
- Williams row used by that block;
- modality at every execution position.

Pending participant slots in the current Williams cycle are included. This lets
the experimenter see the sequence that will be allocated before the participant
folder exists.

## `sequence_grid.md`

This contains the same information as a readable Markdown table, plus the design
ID, design hash, repetition count, allocation count and ledger update timestamp.

## Update behavior

The files are created together with the first successful counterbalanced
session and refreshed after every later participant allocation. When the study
moves into a second cohort cycle, the grid automatically expands to include the
new cycle.

For multiple repetitions, each allocation slot has one row per repetition. The
`assigned_sequence_id` identifies the participant's starting Williams row, while
`block_sequence_id` identifies the actual row used for that repetition block.

## World-blocked designs

When `study_config.yaml` defines `worlds`, every position in the grid is a
condition block of one trial per world, always in the configured world order.
The ledger stores the ordered `worlds`, they are part of the locked design hash,
and `sequence_grid.md` lists them above the table. The grid itself still has
one column per condition position, so it is unchanged in shape.

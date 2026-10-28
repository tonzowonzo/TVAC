# Labels

`hdf5_tags.csv.gz` has one row per LILA track: `clip`, `track` (the track's index in the clip's metadata) and
`human_tags`, the raw human tags of the HDF5 track that the metadata track matches, joined with `|`. It is empty where
no HDF5 track matches or the track has no tags. `scripts/build_tracks.py --tag-file labels/hdf5_tags.csv.gz` maps the
tags with `tvac.data.classes.track_class` into the `label_hdf5` column, as `--hdf5-labels` does from the HDF5 files, so
the track table needs only the LILA metadata. The LILA metadata collapses hierarchical tags ("bird/kiwi" becomes
"bird"); these keep them.

It was written by `scripts/build_tracks.py --hdf5-labels --write-tag-file labels/hdf5_tags.csv.gz`, which refuses to
write while any HDF5 file is unreadable.

**Licence.** The tags are data from The Cacophony Project's
[New Zealand Wildlife Thermal Imaging](https://lila.science/datasets/new-zealand-wildlife-thermal-imaging/) on LILA
BC. This file is changed from them as described above and is published under the same
[Community Data License Agreement – Permissive 1.0](https://cdla.dev/permissive-1-0/), not TVAC's MIT licence.

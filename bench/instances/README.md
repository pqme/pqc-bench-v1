# Benchmark instances

Each instance directory contains a task pinned to a repository commit.
`instance.json` identifies the task, its patch files, and the expected test IDs.
`environment.yaml` specifies the Docker image and the build and test commands.

A whole-migration task covers the full change. A component variant asks for one
part of the change with the rest supplied. Campaign reports identify the track
and, for each component variant, its parent and component.

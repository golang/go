## Tools {#tools}

### Go command {#go-command}

<!-- go.dev/issue/67420 -->
The `-u` flag of `go list -m` now accepts the values `patch` and `major`.
`go list -m -u=patch` reports the latest patch release of each module.
`go list -m -u=major` also reports the latest version of the newest major
version of each module, in the new `MajorUpdate` field of the `Module` struct.

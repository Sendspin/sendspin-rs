# sendspin-rs
=======

> [!WARNING]
> THIS IS A WORK IN PROGRESS.
>
> Want to help? The main priority is reaching RC1 compatibility
> See [Sendspin/backlog#76](https://github.com/Sendspin/backlog/issues/76) for the current state of the work and where help is needed.

Hyper-efficient Rust implementation of the [Sendspin Protocol](https://github.com/Sendspin/spec) for synchronized multi-room audio streaming.

## Features

- **Zero-copy audio pipeline** - Minimal allocations, maximum performance
- **Responsive concurrency** - Urgent controls are handled independently of audio preparation
- **Async I/O** - Efficient WebSocket handling with Tokio
- **Type-safe protocol** - Leverage Rust's type system for correctness

## Current Status

**Phase 1: Foundation** ✅ (Complete)
- Core audio types (Sample, AudioFormat, AudioBuffer)
- Protocol message types with serde serialization
- WebSocket client with handshake
- PCM decoder (16-bit and 24-bit)
- Clock synchronization (NTP-style)

**Current capabilities**
- Ordered role streams with responsive playback controls
- Minimal player example with cpal output
- Async protocol I/O
- Typed player, artwork, and visualizer sessions


## Installing build dependencies

### Debian/Ubuntu/Mint

```
sudo apt install libasound2-dev
```

### Fedora/Centos

```
dnf install alsa-lib-devel
```

## Quick Start

See the [role-session guide](docs/role-sessions.md) for the current receiving API and the
`examples/` directory for complete clients. A minimal player session starts by attaching an
output and returns a `PlayerSession`:

```rust,no_run
fn attach<O: sendspin::audio::PlayerOutput>(
    receiver: sendspin::audio::PlayerReceiver,
    output: O,
) -> sendspin::audio::PlayerSession<O> {
    receiver.attach(output)
}
```

The guide covers output recovery, controls, and prepared audio work.

## Unpaired access

Every connection is encrypted with a key that proves the server's identity once the client is paired with it. This library does not support pairing yet, so every server connects unpaired. Unless you turn on unpaired access, the client closes the connection with `pairing_required` as soon as such a server activates a role or starts playback:

```rust,no_run
use sendspin::{FileStore, ProtocolClientBuilder};
use std::sync::Arc;

let builder = ProtocolClientBuilder::builder()
    .persistence(Arc::new(FileStore::new("sendspin-data")))
    .name("Living Room".to_string())
    .metadata()
    .unpaired_access(true)
    .build();
```

With unpaired access on, any device on your network can act as a server for this client, so only turn it on in a network you trust. The examples turn it on.

The persistence store keeps the client's identity key. Keep it across restarts, since the client gets a new `client_id` whenever the key is lost.

## Player state and persistence

The client reports complete `client/state` snapshots to the server: every
message carries `available`, and every role object it includes is a full
snapshot. Availability is set once at build time via `initial_sync_state`
or toggled at runtime with `enter_external_source()` /`exit_external_source()`;
while unavailable the client discards audio but still processes stream
lifecycle messages.

The server only honors player commands the latest reported
`supported_commands` advertises: a command outside that list is ignored, and
capability changes take effect with the next `client/state` actually
written.

Player output timing and the format preference are application-owned:

- **Persist `output_delay_ms`** across reboots and server reconnects -
  required by the spec (and worth keeping per audio output, since it
  compensates for speakers or amplifiers beyond the device's port).
- **Persist `volume`/`muted`** - recommended, for the same reason.
- These belong in your own application state (see `controls.json` in
  `examples/player`), **not** the library's persistence store, which only
  keeps the identity key above.
- `set_player_format`/`clear_player_format` express a codec preference in
  `client/state`; `set_player_state` reports other player fields.

## Applied server state

Use `ProtocolClient::server_state()`, `Connection.server_state`, or
`ManagedConnection.server_state` to display the library's applied metadata,
color, and controller snapshots. Enable the roles you need on the builder;
only roles activated by the server have state.

Metadata and color take effect at their own server-clock timestamps, using
the current clock estimate without waiting for audio synchronization. A future
snapshot replaces that role's pending update; a past or present snapshot
applies immediately and cancels the pending update. Controller snapshots apply
immediately. An omitted role preserves its current and pending state, while
omitted optional fields inside an applied role snapshot clear those fields.

The watch holds the latest applied snapshots, not a lossless event stream.
Read the initial value too, and clone a borrowed snapshot before awaiting or
performing work that could block the receiver. Treat `None` as cleared state:
role removal clears that role, and connection termination resets all roles to
empty before closing the watch. A reconnect or managed-connection replacement
has a fresh watch.

```rust,no_run
async fn display_metadata(connection: sendspin::protocol::Connection) {
    let mut applied = connection.server_state;
    let _guard = connection.guard;
    drop(connection.messages);
    drop(connection.player);
    drop(connection.artwork);
    drop(connection.visualizer);

    loop {
        let snapshot = applied.borrow_and_update().clone();
        println!("{:?}", snapshot.metadata);
        if applied.changed().await.is_err() {
            break;
        }
    }
}
```

Raw `Message::ServerState` messages on `Connection.messages` remain available
for diagnostics and may describe a future update; receipt is not application.
Drop the raw receiver if it is unused, or keep draining it for other protocol
messages your application needs. The examples `server_initiated_metadata`,
`controller_only`, and `minimal_test` display applied watches and consume
non-state messages separately; the managed metadata example still feeds group
playback changes into the manager's last-played policy.

## Architecture

See [docs/rust-thoughts.md](docs/rust-thoughts.md) for detailed architecture and implementation notes.

## Development

```bash
# Build
cargo build

# Run tests
cargo test

# Run examples
cargo run --example basic_client

# Build with optimizations
cargo build --release
```

### Verification (cargo-make)

```bash
# Install cargo-make (one time)
cargo install cargo-make

# Run the full verification suite
cargo make verify
```

`cargo make verify` runs: tests, Clippy, doc build, doctests, and formatting checks.

## Testing

```bash
# Run all tests
cargo test

# Run specific test
cargo test test_sample_from_i16

# Run with logging
RUST_LOG=debug cargo test
```

## License

MIT OR Apache-2.0

## Contributing

Contributions welcome! Please open an issue or PR.

use sendspin::protocol::messages::{
    Activity, ArtworkChannel, ArtworkChannelState, ArtworkClientState, ArtworkFormatRequest,
    ArtworkSource, ArtworkStateFormat, ArtworkV1Support, AudioFormatSpec, CipherSuite,
    ClientCommand, ClientGoodbye, ClientHello, ClientInit, ClientState, ClientTime, ColorState,
    ControllerCommand, ControllerCommandType, DeviceInfo, GoodbyeReason, ImageFormat, Message,
    PlaybackState, PlayerCommandType, PlayerState, PlayerStateCommand, PlayerV1Support, RepeatMode,
    ServerTime, SpectrumConfig, SpectrumScale, StreamArtworkChannelConfig, StreamRequestFormat,
    StreamVisualizerConfig, SupportedPairMethods, UnpairedAccess, VisualizerDataType,
    VisualizerFormatRequest, VisualizerV1Support,
};

// =============================================================================
// Handshake Tests
// =============================================================================

fn rc1_roundtrip(value: serde_json::Value) -> serde_json::Value {
    let result = serde_json::from_value::<Message>(value.clone());
    assert!(
        result.is_ok(),
        "RC1 message must deserialize: {value}: {result:?}"
    );
    serde_json::to_value(result.unwrap()).unwrap()
}

#[test]
fn rc1_player_hello_omits_supported_commands() {
    let support = PlayerV1Support {
        supported_formats: vec![AudioFormatSpec {
            codec: "pcm".into(),
            channels: 2,
            sample_rate: 48_000,
            bit_depth: 16,
        }],
        buffer_capacity: 1024,
        supported_commands: vec!["volume".into(), "mute".into()],
    };
    let value = serde_json::to_value(support).unwrap();
    assert!(value.get("supported_commands").is_none());
}

#[test]
fn rc1_client_state_preserves_availability() {
    for available in [true, false] {
        let value = serde_json::json!({
            "type": "client/state",
            "payload": {"available": available}
        });
        assert_eq!(rc1_roundtrip(value.clone()), value);
    }
}

#[test]
fn rc1_client_state_requires_availability() {
    assert!(serde_json::from_value::<Message>(serde_json::json!({
        "type": "client/state",
        "payload": {}
    }))
    .is_err());
}

#[test]
fn rc1_player_state_preserves_complete_snapshot() {
    let value = serde_json::json!({
        "type": "client/state",
        "payload": {
            "available": true,
            "player": {
                "volume": 37,
                "muted": true,
                "output_delay_ms": 123,
                "required_lead_time_ms": 250,
                "min_buffer_ms": 500,
                "supported_commands": ["volume", "mute", "set_output_delay"],
                "format": {
                    "codec": "pcm",
                    "channels": 2,
                    "sample_rate": 48000,
                    "bit_depth": 16
                }
            }
        }
    });
    assert_eq!(rc1_roundtrip(value.clone()), value);
}

#[test]
fn rc1_player_state_preserves_output_delay() {
    let value = rc1_roundtrip(serde_json::json!({
        "type": "client/state",
        "payload": {
            "available": true,
            "player": {
                "output_delay_ms": 123,
                "required_lead_time_ms": 250,
                "min_buffer_ms": 500,
                "supported_commands": []
            }
        }
    }));
    assert_eq!(value["payload"]["player"]["output_delay_ms"], 123);
    assert!(value["payload"]["player"].get("static_delay_ms").is_none());
}

#[test]
fn rc1_player_state_preserves_format_preference() {
    let format = serde_json::json!({
        "codec": "flac", "channels": 2, "sample_rate": 48000, "bit_depth": 24
    });
    let value = rc1_roundtrip(serde_json::json!({
        "type": "client/state",
        "payload": {
            "available": true,
            "player": {
                "output_delay_ms": 0,
                "required_lead_time_ms": 250,
                "min_buffer_ms": 500,
                "supported_commands": [],
                "format": format.clone()
            }
        }
    }));
    assert_eq!(value["payload"]["player"]["format"], format);
}

#[test]
fn rc1_player_state_omits_unset_format_preference() {
    let value = rc1_roundtrip(serde_json::json!({
        "type": "client/state",
        "payload": {
            "available": true,
            "player": {
                "output_delay_ms": 0,
                "required_lead_time_ms": 250,
                "min_buffer_ms": 500,
                "supported_commands": []
            }
        }
    }));
    assert!(value["payload"]["player"].get("format").is_none());
}

#[test]
fn rc1_player_command_preserves_output_delay() {
    let value = serde_json::json!({
        "type": "server/command",
        "payload": {"player": {"command": "set_output_delay", "output_delay_ms": 123}}
    });
    assert_eq!(rc1_roundtrip(value.clone()), value);
}

#[test]
fn rc1_stream_start_preserves_transmit_timestamp() {
    let value = serde_json::json!({
        "type": "stream/start",
        "payload": {
            "server_transmitted": 123456789,
            "player": {"codec": "pcm", "channels": 2, "sample_rate": 48000, "bit_depth": 16}
        }
    });
    assert_eq!(rc1_roundtrip(value.clone()), value);
}

#[test]
fn rc1_stream_clear_preserves_transmit_timestamp() {
    let value = serde_json::json!({
        "type": "stream/clear",
        "payload": {"server_transmitted": 123456789, "roles": ["player"]}
    });
    assert_eq!(rc1_roundtrip(value.clone()), value);
}

#[test]
fn test_player_state_rc1_fields_roundtrip() {
    let value = serde_json::json!({
        "volume": 37,
        "muted": true,
        "output_delay_ms": 123,
        "required_lead_time_ms": 250,
        "min_buffer_ms": 500,
        "supported_commands": ["volume", "mute", "set_output_delay"],
        "format": {"codec": "flac", "channels": 2, "sample_rate": 48000, "bit_depth": 24}
    });
    let player: PlayerState = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(player.output_delay_ms, 123);
    assert_eq!(
        player.supported_commands,
        vec![
            PlayerStateCommand::Volume,
            PlayerStateCommand::Mute,
            PlayerStateCommand::SetOutputDelay
        ]
    );
    assert_eq!(serde_json::to_value(player).unwrap(), value);
}

#[test]
fn test_player_format_preference_requires_complete_format() {
    let format = serde_json::json!({
        "codec": "pcm", "channels": 2, "sample_rate": 48000, "bit_depth": 16
    });
    for field in ["codec", "channels", "sample_rate", "bit_depth"] {
        let mut incomplete = format.clone();
        incomplete.as_object_mut().unwrap().remove(field);
        assert!(
            serde_json::from_value::<PlayerState>(serde_json::json!({
                "format": incomplete
            }))
            .is_err(),
            "preferred format must include {field}"
        );
    }
}

#[test]
fn test_stream_control_requires_transmit_timestamp() {
    for message_type in ["stream/start", "stream/clear"] {
        assert!(
            serde_json::from_value::<Message>(serde_json::json!({
                "type": message_type,
                "payload": {}
            }))
            .is_err(),
            "{message_type} must include server_transmitted"
        );
        for timestamp in [i64::MIN, 0, i64::MAX] {
            let value = serde_json::json!({
                "type": message_type,
                "payload": {"server_transmitted": timestamp}
            });
            assert_eq!(rc1_roundtrip(value.clone()), value);
        }
    }
}

#[test]
fn test_client_init_serialization() {
    let init = Message::ClientInit(ClientInit {
        client_id: "AAAA".to_string(),
        version: 1,
        suite: CipherSuite::ChaChaPolySha256,
    });
    assert_eq!(
        serde_json::to_string(&init).unwrap(),
        r#"{"type":"client/init","payload":{"client_id":"AAAA","version":1,"suite":"25519_ChaChaPoly_SHA256"}}"#
    );
}

#[test]
fn test_server_activate_without_roles_deserializes() {
    let json = r#"{"type":"server/activate","payload":{"activities":["playback","pairing"]}}"#;
    match serde_json::from_str::<Message>(json).unwrap() {
        Message::ServerActivate(activate) => {
            assert_eq!(
                activate.activities,
                vec![Activity::Playback, Activity::Pairing]
            );
            assert_eq!(activate.active_roles, None);
        }
        other => panic!("Expected ServerActivate, got {other:?}"),
    }
}

#[test]
fn test_client_hello_serialization() {
    let hello = ClientHello {
        name: "Test Player".to_string(),
        supported_roles: vec!["player@v1".to_string()],
        device_info: Some(DeviceInfo {
            product_name: Some("Sendspin-RS Player".to_string()),
            manufacturer: Some("Sendspin".to_string()),
            software_version: Some("0.1.0".to_string()),
            mac_address: None,
        }),
        player_v1_support: Some(PlayerV1Support {
            supported_formats: vec![AudioFormatSpec {
                codec: "pcm".to_string(),
                channels: 2,
                sample_rate: 48000,
                bit_depth: 24,
            }],
            buffer_capacity: 50 * 1024 * 1024, // 50 MB
            supported_commands: vec!["volume".to_string(), "mute".to_string()],
        }),
        artwork_v1_support: None,
        visualizer_v1_support: None,
        supported_pair_methods: SupportedPairMethods::default(),
        unpaired_access: UnpairedAccess { enabled: true },
    };

    let message = Message::ClientHello(hello);
    let json = serde_json::to_string(&message).unwrap();

    assert!(json.contains("\"type\":\"client/hello\""));
    assert!(json.contains("\"unpaired_access\":{\"enabled\":true}"));
    assert!(json.contains("\"supported_pair_methods\":{\"pairing_psk\":{}}"));
    assert!(json.contains("\"player@v1_support\""));
    assert!(json.contains("\"player@v1\""));
}

#[test]
fn test_server_hello_deserialization() {
    let json = r#"{
        "type": "server/hello",
        "payload": {
            "name": "Test Server",
            "languages": ["en", "de"]
        }
    }"#;

    let message: Message = serde_json::from_str(json).unwrap();

    match message {
        Message::ServerHello(hello) => {
            assert_eq!(hello.name, "Test Server");
            assert_eq!(
                hello.languages,
                Some(vec!["en".to_string(), "de".to_string()])
            );
        }
        _ => panic!("Expected ServerHello"),
    }
}

// =============================================================================
// State Tests
// =============================================================================

#[test]
fn test_client_state_serialization() {
    let state = ClientState {
        artwork: None,
        available: true,
        player: Some(PlayerState {
            volume: Some(100),
            muted: Some(false),
            output_delay_ms: 0,
            required_lead_time_ms: 500,
            min_buffer_ms: 500,
            supported_commands: Vec::new(),
            format: None,
        }),
    };

    let message = Message::ClientState(state);
    let json = serde_json::to_string(&message).unwrap();

    assert!(json.contains("\"type\":\"client/state\""));
    assert!(json.contains("\"available\":true"));
    assert!(json.contains("\"volume\":100"));
    assert!(json.contains("\"output_delay_ms\":0"));
}

#[test]
fn test_client_state_reports_unavailable_for_external_source() {
    let state = ClientState {
        artwork: None,
        available: false,
        player: None,
    };

    let message = Message::ClientState(state);
    let json = serde_json::to_string(&message).unwrap();

    assert!(json.contains("\"available\":false"));
}

#[test]
#[allow(deprecated)]
fn test_server_state_metadata_deserialization() {
    let json = r#"{
        "type": "server/state",
        "payload": {
            "metadata": {
                "timestamp": 1234567890,
                "title": "Test Song",
                "artist": "Test Artist",
                "album": "Test Album",
                "year": 2024,
                "track": 3,
                "progress": {
                    "track_progress": 60000,
                    "track_duration": 180000,
                    "playback_speed": 1000
                },
                "repeat": "off",
                "shuffle": false
            }
        }
    }"#;

    let message: Message = serde_json::from_str(json).unwrap();

    match message {
        Message::ServerState(state) => {
            let metadata = state.metadata.expect("Expected metadata");
            assert_eq!(metadata.timestamp, 1234567890);
            assert_eq!(metadata.title, Some("Test Song".to_string()));
            assert_eq!(metadata.artist, Some("Test Artist".to_string()));
            assert_eq!(metadata.album, Some("Test Album".to_string()));
            assert_eq!(metadata.year, Some(2024));
            assert_eq!(metadata.track, Some(3));

            let progress = metadata.progress.expect("Expected progress");
            assert_eq!(progress.track_progress, 60000);
            assert_eq!(progress.track_duration, 180000);
            assert_eq!(progress.playback_speed, 1000);

            assert_eq!(metadata.repeat, Some(RepeatMode::Off));
            assert_eq!(metadata.shuffle, Some(false));
        }
        _ => panic!("Expected ServerState"),
    }
}

#[test]
fn controller_snapshot_requires_repeat_and_shuffle() {
    let complete = serde_json::json!({
        "type": "server/state",
        "payload": {"controller": {
            "supported_commands": [], "volume": 75, "muted": false,
            "repeat": "off", "shuffle": false
        }}
    });
    for field in ["repeat", "shuffle"] {
        let mut missing = complete.clone();
        missing["payload"]["controller"]
            .as_object_mut()
            .unwrap()
            .remove(field);
        assert!(
            serde_json::from_value::<Message>(missing).is_err(),
            "missing {field}"
        );
        let mut null = complete.clone();
        null["payload"]["controller"][field] = serde_json::Value::Null;
        assert!(
            serde_json::from_value::<Message>(null).is_err(),
            "null {field}"
        );
    }
    let parsed: Message = serde_json::from_value(complete.clone()).unwrap();
    let encoded = serde_json::to_value(parsed).unwrap();
    assert_eq!(
        encoded["payload"]["controller"],
        complete["payload"]["controller"]
    );
}

#[test]
fn test_server_state_controller_deserialization() {
    let json = r#"{
        "type": "server/state",
        "payload": {
            "controller": {
                "supported_commands": ["play", "next", "previous", "volume", "mute"],
                "volume": 75,
                "muted": false,
                "repeat": "all",
                "shuffle": true
            }
        }
    }"#;

    let message: Message = serde_json::from_str(json).unwrap();

    match message {
        Message::ServerState(state) => {
            let controller = state.controller.expect("Expected controller");
            assert_eq!(controller.volume, 75);
            assert!(!controller.muted);
            assert_eq!(controller.repeat, RepeatMode::All);
            assert!(controller.shuffle);
            assert!(controller.supported_commands.contains(&"play".to_string()));
            assert!(controller
                .supported_commands
                .contains(&"volume".to_string()));
        }
        _ => panic!("Expected ServerState"),
    }
}

// =============================================================================
// Command Tests
// =============================================================================

#[test]
fn test_client_command_serialization() {
    let command = ClientCommand {
        controller: Some(ControllerCommand {
            command: ControllerCommandType::Play,
            volume: None,
            mute: None,
            position_ms: None,
            offset_ms: None,
        }),
    };

    let message = Message::ClientCommand(command);
    let json = serde_json::to_string(&message).unwrap();

    assert!(json.contains("\"type\":\"client/command\""));
    assert!(json.contains("\"command\":\"play\""));
}

#[test]
fn test_server_command_deserialization() {
    let json = r#"{
        "type": "server/command",
        "payload": {
            "player": {
                "command": "volume",
                "volume": 80
            }
        }
    }"#;

    let message: Message = serde_json::from_str(json).unwrap();

    match message {
        Message::ServerCommand(cmd) => {
            let player = cmd.player.expect("Expected player command");
            assert_eq!(player.command, PlayerCommandType::Volume);
            assert_eq!(player.volume, Some(80));
            assert!(player.mute.is_none());
            assert!(player.output_delay_ms.is_none());
        }
        _ => panic!("Expected ServerCommand"),
    }
}

#[test]
fn test_server_command_set_output_delay() {
    let json = r#"{
        "type": "server/command",
        "payload": {
            "player": {
                "command": "set_output_delay",
                "output_delay_ms": 250
            }
        }
    }"#;

    let message: Message = serde_json::from_str(json).unwrap();

    match message {
        Message::ServerCommand(cmd) => {
            let player = cmd.player.expect("Expected player command");
            assert_eq!(player.command, PlayerCommandType::SetOutputDelay);
            assert_eq!(player.output_delay_ms, Some(250));
            assert!(player.volume.is_none());
        }
        _ => panic!("Expected ServerCommand"),
    }
}

#[test]
fn test_client_command_volume() {
    let command = ClientCommand {
        controller: Some(ControllerCommand {
            command: ControllerCommandType::Volume,
            volume: Some(50),
            mute: None,
            position_ms: None,
            offset_ms: None,
        }),
    };

    let message = Message::ClientCommand(command);
    let json = serde_json::to_string(&message).unwrap();

    assert!(json.contains("\"volume\":50"));
}

#[test]
fn test_client_command_seek() {
    let command = ClientCommand {
        controller: Some(ControllerCommand {
            command: ControllerCommandType::Seek,
            volume: None,
            mute: None,
            position_ms: Some(90_500),
            offset_ms: None,
        }),
    };

    let message = Message::ClientCommand(command);
    let json = serde_json::to_string(&message).unwrap();

    assert!(json.contains("\"command\":\"seek\""));
    assert!(json.contains("\"position_ms\":90500"));
    assert!(!json.contains("offset_ms"));

    // Round-trip: the serialized form must deserialize back identically.
    let parsed: Message = serde_json::from_str(&json).unwrap();
    match parsed {
        Message::ClientCommand(cmd) => {
            let ctrl = cmd.controller.expect("Expected controller command");
            assert_eq!(ctrl.command, ControllerCommandType::Seek);
            assert_eq!(ctrl.position_ms, Some(90_500));
            assert!(ctrl.offset_ms.is_none());
        }
        _ => panic!("Expected ClientCommand"),
    }
}

#[test]
fn test_client_command_seek_relative() {
    let command = ClientCommand {
        controller: Some(ControllerCommand {
            command: ControllerCommandType::SeekRelative,
            volume: None,
            mute: None,
            position_ms: None,
            offset_ms: Some(-10_000),
        }),
    };

    let message = Message::ClientCommand(command);
    let json = serde_json::to_string(&message).unwrap();

    assert!(json.contains("\"command\":\"seek_relative\""));
    assert!(json.contains("\"offset_ms\":-10000"));
    assert!(!json.contains("position_ms"));

    // Round-trip: the serialized form must deserialize back identically,
    // preserving the negative offset.
    let parsed: Message = serde_json::from_str(&json).unwrap();
    match parsed {
        Message::ClientCommand(cmd) => {
            let ctrl = cmd.controller.expect("Expected controller command");
            assert_eq!(ctrl.command, ControllerCommandType::SeekRelative);
            assert_eq!(ctrl.offset_ms, Some(-10_000));
            assert!(ctrl.position_ms.is_none());
        }
        _ => panic!("Expected ClientCommand"),
    }
}

#[test]
fn test_server_state_controller_seek_max_ms() {
    let json = r#"{
        "type": "server/state",
        "payload": {
            "controller": {
                "supported_commands": ["play", "seek", "seek_relative"],
                "volume": 75,
                "muted": false,
                "repeat": "off",
                "shuffle": false,
                "seek_max_ms": 245000
            }
        }
    }"#;

    let message: Message = serde_json::from_str(json).unwrap();

    match message {
        Message::ServerState(state) => {
            let controller = state.controller.expect("Expected controller");
            assert_eq!(controller.seek_max_ms, Some(245_000));
            assert!(controller.supported_commands.contains(&"seek".to_string()));
            assert!(controller
                .supported_commands
                .contains(&"seek_relative".to_string()));
        }
        _ => panic!("Expected ServerState"),
    }
}

#[test]
fn test_server_state_controller_seek_max_ms_absent_is_none() {
    // Servers omit seek_max_ms when the seekable range is unknown; older
    // servers never send it. Both must deserialize to None.
    let json = r#"{
        "type": "server/state",
        "payload": {
            "controller": {
                "supported_commands": ["play", "seek_relative"],
                "volume": 75,
                "muted": false,
                "repeat": "off",
                "shuffle": false
            }
        }
    }"#;

    let message: Message = serde_json::from_str(json).unwrap();

    match message {
        Message::ServerState(state) => {
            let controller = state.controller.expect("Expected controller");
            assert_eq!(controller.seek_max_ms, None);
        }
        _ => panic!("Expected ServerState"),
    }
}

#[test]
fn test_server_state_color_deserialization() {
    let json = r#"{
        "type": "server/state",
        "payload": {
            "color": {
                "timestamp": 1234567890,
                "background_dark": [18, 24, 32],
                "background_light": [240, 244, 248],
                "primary": [200, 60, 40],
                "accent": [40, 120, 200],
                "on_dark": [235, 235, 235],
                "on_light": [30, 30, 30]
            }
        }
    }"#;

    let message: Message = serde_json::from_str(json).unwrap();

    match message {
        Message::ServerState(state) => {
            let color = state.color.expect("Expected color state");
            assert_eq!(color.timestamp, 1_234_567_890);
            assert_eq!(color.background_dark, Some([18, 24, 32]));
            assert_eq!(color.background_light, Some([240, 244, 248]));
            assert_eq!(color.primary, Some([200, 60, 40]));
            assert_eq!(color.accent, Some([40, 120, 200]));
            assert_eq!(color.on_dark, Some([235, 235, 235]));
            assert_eq!(color.on_light, Some([30, 30, 30]));
        }
        _ => panic!("Expected ServerState"),
    }
}

#[test]
fn test_server_state_color_sparse_fields_are_none() {
    // The server sends only the palette entries it has; all color fields
    // besides timestamp are optional.
    let json = r#"{
        "type": "server/state",
        "payload": {
            "color": {
                "timestamp": 1234567890,
                "primary": [200, 60, 40]
            }
        }
    }"#;

    let message: Message = serde_json::from_str(json).unwrap();

    match message {
        Message::ServerState(state) => {
            let color = state.color.expect("Expected color state");
            assert_eq!(color.primary, Some([200, 60, 40]));
            assert_eq!(color.background_dark, None);
            assert_eq!(color.background_light, None);
            assert_eq!(color.accent, None);
            assert_eq!(color.on_dark, None);
            assert_eq!(color.on_light, None);
        }
        _ => panic!("Expected ServerState"),
    }
}

#[test]
fn test_server_state_color_null_clears_role_state() {
    // A whole role object set to null clears all of that role's state; it
    // must at minimum deserialize without error.
    let json = r#"{
        "type": "server/state",
        "payload": {
            "color": null
        }
    }"#;

    let message: Message = serde_json::from_str(json).unwrap();

    match message {
        Message::ServerState(state) => {
            assert!(state.color.is_none());
        }
        _ => panic!("Expected ServerState"),
    }
}

#[test]
fn test_color_state_serialization_skips_absent_fields() {
    let color = ColorState {
        timestamp: 42,
        background_dark: Some([0, 0, 0]),
        background_light: None,
        primary: None,
        accent: None,
        on_dark: None,
        on_light: None,
    };

    let json = serde_json::to_string(&color).unwrap();

    assert!(json.contains("\"timestamp\":42"));
    assert!(json.contains("\"background_dark\":[0,0,0]"));
    assert!(!json.contains("background_light"));
    assert!(!json.contains("primary"));
    assert!(!json.contains("accent"));
    assert!(!json.contains("on_dark"));
    assert!(!json.contains("on_light"));
}

#[test]
fn test_color_component_out_of_range_rejected() {
    // RGB components are 0-255; 256 does not fit in a u8.
    let json = r#"{
        "timestamp": 42,
        "primary": [256, 0, 0]
    }"#;

    assert!(serde_json::from_str::<ColorState>(json).is_err());
}

#[test]
fn test_color_wrong_component_count_rejected() {
    // Colors are exactly [R, G, B].
    let json = r#"{
        "timestamp": 42,
        "primary": [10, 20]
    }"#;

    assert!(serde_json::from_str::<ColorState>(json).is_err());
}

// =============================================================================
// Stream Control Tests
// =============================================================================

#[test]
fn test_stream_start_deserialization() {
    let json = r#"{
        "type": "stream/start",
        "payload": {
            "server_transmitted": 1000,
            "player": {
                "codec": "pcm",
                "sample_rate": 48000,
                "channels": 2,
                "bit_depth": 24
            }
        }
    }"#;

    let message: Message = serde_json::from_str(json).unwrap();

    match message {
        Message::StreamStart(start) => {
            let player = start.player.expect("Expected player config");
            assert_eq!(player.codec, "pcm");
            assert_eq!(player.sample_rate, 48000);
            assert_eq!(player.channels, 2);
            assert_eq!(player.bit_depth, 24);
            assert!(start.artwork.is_none());
            assert!(start.visualizer.is_none());
        }
        _ => panic!("Expected StreamStart"),
    }
}

#[test]
fn test_visualizer_negotiation_serialization() {
    let hello = ClientHello {
        name: "Visualizer".to_string(),
        supported_roles: vec!["visualizer@v1".to_string()],
        device_info: None,
        player_v1_support: None,
        artwork_v1_support: None,
        visualizer_v1_support: Some(VisualizerV1Support {
            types: vec![VisualizerDataType::Loudness, VisualizerDataType::Spectrum],
            buffer_capacity: 4096,
            rate_max: 60,
            spectrum: Some(SpectrumConfig {
                n_disp_bins: 32,
                scale: SpectrumScale::Mel,
                f_min: 40,
                f_max: 16_000,
            }),
        }),
        supported_pair_methods: SupportedPairMethods::default(),
        unpaired_access: UnpairedAccess { enabled: false },
    };
    let json = serde_json::to_string(&Message::ClientHello(hello)).unwrap();
    assert!(json.contains("\"visualizer@v1_support\""));
    assert!(json.contains("\"types\":[\"loudness\",\"spectrum\"]"));
    assert!(json.contains("\"scale\":\"mel\""));

    let start: Message = serde_json::from_str(
        r#"{
            "type": "stream/start",
            "payload": {
                "server_transmitted": 1000,
                "visualizer": {
                    "types": ["beat", "peak"],
                    "rate_max": 30,
                    "tracks_downbeats": true
                }
            }
        }"#,
    )
    .unwrap();
    match start {
        Message::StreamStart(start) => {
            assert_eq!(
                start.visualizer,
                Some(StreamVisualizerConfig {
                    types: vec![VisualizerDataType::Beat, VisualizerDataType::Peak],
                    rate_max: 30,
                    tracks_downbeats: Some(true),
                    spectrum: None,
                })
            );
        }
        other => panic!("expected stream/start, got {other:?}"),
    }

    let request = StreamRequestFormat {
        artwork: None,
        visualizer: Some(VisualizerFormatRequest {
            types: Some(vec![VisualizerDataType::FPeak]),
            rate_max: Some(24),
            spectrum: None,
        }),
    };
    let json = serde_json::to_string(&Message::StreamRequestFormat(request)).unwrap();
    assert!(json.contains("\"visualizer\""));
    assert!(json.contains("\"f_peak\""));

    let partial = VisualizerFormatRequest {
        types: Some(vec![VisualizerDataType::Spectrum]),
        rate_max: None,
        spectrum: None,
    };
    assert!(partial.validate().is_ok());
    let empty = VisualizerFormatRequest {
        types: None,
        rate_max: None,
        spectrum: None,
    };
    assert!(empty.validate().is_err());
}

#[test]
fn test_stream_end_deserialization() {
    let json = r#"{
        "type": "stream/end",
        "payload": {
            "roles": ["player@v1"]
        }
    }"#;

    let message: Message = serde_json::from_str(json).unwrap();

    match message {
        Message::StreamEnd(end) => {
            assert_eq!(end.roles, Some(vec!["player@v1".to_string()]));
        }
        _ => panic!("Expected StreamEnd"),
    }
}

#[test]
fn test_stream_clear_deserialization() {
    let json = r#"{
        "type": "stream/clear",
        "payload": {"server_transmitted": 1000}
    }"#;

    let message: Message = serde_json::from_str(json).unwrap();

    match message {
        Message::StreamClear(clear) => {
            assert!(clear.roles.is_none());
        }
        _ => panic!("Expected StreamClear"),
    }
}

#[test]
fn test_stream_request_format_serialization() {
    let request = StreamRequestFormat {
        artwork: Some(ArtworkFormatRequest {
            channel: 0,
            source: Some(ArtworkSource::Album),
            format: Some(ImageFormat::Jpeg),
            media_width: Some(600),
            media_height: Some(600),
        }),
        visualizer: None,
    };

    let message = Message::StreamRequestFormat(request);
    let json = serde_json::to_string(&message).unwrap();

    assert!(json.contains("\"type\":\"stream/request-format\""));
    assert!(
        !json.contains("\"player\""),
        "the player leg moved to client/state in RC1"
    );
    assert!(json.contains("\"source\":\"album\""));
    assert!(json.contains("\"format\":\"jpeg\""));
}

#[test]
fn test_stream_request_format_omits_unspecified_fields() {
    let request = StreamRequestFormat {
        artwork: Some(ArtworkFormatRequest {
            channel: 0,
            source: Some(ArtworkSource::Album),
            format: None,
            media_width: None,
            media_height: None,
        }),
        visualizer: None,
    };

    let json = serde_json::to_string(&Message::StreamRequestFormat(request)).unwrap();

    assert!(json.contains("\"type\":\"stream/request-format\""));
    assert!(json.contains("\"artwork\""));
    assert!(json.contains("\"source\":\"album\""));
    assert!(!json.contains("\"player\""));
    assert!(!json.contains("\"visualizer\""));
    assert!(!json.contains("\"media_width\""));
    assert!(!json.contains("\"media_height\""));
}

// =============================================================================
// Group Tests
// =============================================================================

#[test]
fn test_group_update_deserialization() {
    let json = r#"{
        "type": "group/update",
        "payload": {
            "playback_state": "playing",
            "group_id": "living-room",
            "group_name": "Living Room"
        }
    }"#;

    let message: Message = serde_json::from_str(json).unwrap();

    match message {
        Message::GroupUpdate(update) => {
            assert_eq!(update.playback_state, Some(PlaybackState::Playing));
            assert_eq!(update.group_id, Some("living-room".to_string()));
            assert_eq!(update.group_name, Some("Living Room".to_string()));
        }
        _ => panic!("Expected GroupUpdate"),
    }
}

// Test all playback state variants (per spec: only 'playing' and 'stopped')
#[test]
fn test_playback_state_variants() {
    let states = [
        (r#""playing""#, PlaybackState::Playing),
        (r#""stopped""#, PlaybackState::Stopped),
    ];

    for (json_val, expected) in states {
        let parsed: PlaybackState = serde_json::from_str(json_val).unwrap();
        assert_eq!(parsed, expected);
    }
}

// =============================================================================
// Goodbye Tests
// =============================================================================

#[test]
fn test_client_goodbye_serialization() {
    let goodbye = ClientGoodbye {
        reason: GoodbyeReason::AnotherServer,
    };

    let message = Message::ClientGoodbye(goodbye);
    let json = serde_json::to_string(&message).unwrap();

    assert!(json.contains("\"type\":\"client/goodbye\""));
    assert!(json.contains("\"reason\":\"another_server\""));
}

#[test]
fn test_goodbye_reason_variants() {
    let reasons = [
        (r#""another_server""#, GoodbyeReason::AnotherServer),
        (r#""shutdown""#, GoodbyeReason::Shutdown),
        (r#""restart""#, GoodbyeReason::Restart),
        (r#""user_request""#, GoodbyeReason::UserRequest),
    ];

    for (json_val, expected) in reasons {
        let parsed: GoodbyeReason = serde_json::from_str(json_val).unwrap();
        assert_eq!(parsed, expected);
    }
}

// =============================================================================
// Repeat Mode Tests
// =============================================================================

#[test]
fn test_repeat_mode_variants() {
    let modes = [
        (r#""off""#, RepeatMode::Off),
        (r#""one""#, RepeatMode::One),
        (r#""all""#, RepeatMode::All),
    ];

    for (json_val, expected) in modes {
        let parsed: RepeatMode = serde_json::from_str(json_val).unwrap();
        assert_eq!(parsed, expected);
    }
}

// =============================================================================
// Artwork Tests
// =============================================================================

#[test]
fn test_artwork_channel_state_roundtrip() {
    for (source, format, source_name, format_name) in [
        (
            ArtworkSource::Album,
            ArtworkStateFormat::Jpeg,
            "album",
            "jpeg",
        ),
        (
            ArtworkSource::Artist,
            ArtworkStateFormat::Png,
            "artist",
            "png",
        ),
    ] {
        let channel = ArtworkChannelState {
            source,
            format: Some(format),
            width: Some(320),
            height: Some(240),
        };
        let json = serde_json::to_string(&channel).unwrap();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&json).unwrap(),
            serde_json::json!({
                "source": source_name,
                "format": format_name,
                "width": 320,
                "height": 240
            })
        );
        assert_eq!(
            serde_json::from_str::<ArtworkChannelState>(&json).unwrap(),
            channel
        );
    }
}

#[test]
fn test_disabled_artwork_channel_state_roundtrip() {
    let json = r#"{"source":"none"}"#;
    let channel: ArtworkChannelState = serde_json::from_str(json).unwrap();
    assert_eq!(channel.source, ArtworkSource::None);
    assert!(channel.format.is_none());
    assert!(channel.width.is_none());
    assert!(channel.height.is_none());
    assert_eq!(serde_json::to_string(&channel).unwrap(), json);
}

#[test]
fn test_client_state_artwork_roundtrip() {
    let json = serde_json::json!({
        "type": "client/state",
        "payload": {
            "available": true,
            "artwork": {
                "channels": [
                    {"source": "album", "format": "jpeg", "width": 640, "height": 480},
                    {"source": "none"},
                    {"source": "artist", "format": "png", "width": 320, "height": 240}
                ]
            }
        }
    });
    let message: Message = serde_json::from_value(json.clone()).unwrap();
    let Message::ClientState(state) = &message else {
        panic!("expected client/state");
    };
    assert!(state.available);
    assert!(state.player.is_none());
    let artwork = state.artwork.as_ref().unwrap();
    assert_eq!(artwork.channels.len(), 3);
    assert_eq!(artwork.channels[0].source, ArtworkSource::Album);
    assert_eq!(artwork.channels[1].source, ArtworkSource::None);
    assert_eq!(artwork.channels[2].source, ArtworkSource::Artist);
    let artwork_json = serde_json::to_string(artwork).unwrap();
    assert_eq!(
        serde_json::from_str::<ArtworkClientState>(&artwork_json).unwrap(),
        *artwork
    );
    assert_eq!(serde_json::to_value(&message).unwrap(), json);
}

#[test]
fn test_artwork_v1_support_serialization() {
    let support = ArtworkV1Support {
        channels: vec![
            ArtworkChannel {
                source: ArtworkSource::Album,
                format: ImageFormat::Jpeg,
                media_width: 800,
                media_height: 800,
            },
            ArtworkChannel {
                source: ArtworkSource::Artist,
                format: ImageFormat::Png,
                media_width: 400,
                media_height: 400,
            },
        ],
    };

    let json = serde_json::to_string(&support).unwrap();

    assert!(json.contains("\"source\":\"album\""));
    assert!(json.contains("\"format\":\"jpeg\""));
    assert!(json.contains("\"media_width\":800"));
    assert!(json.contains("\"source\":\"artist\""));
    assert!(json.contains("\"format\":\"png\""));
}

#[test]
fn test_artwork_source_variants() {
    let sources = [
        (r#""album""#, ArtworkSource::Album),
        (r#""artist""#, ArtworkSource::Artist),
        (r#""none""#, ArtworkSource::None),
    ];

    for (json_val, expected) in sources {
        let parsed: ArtworkSource = serde_json::from_str(json_val).unwrap();
        assert_eq!(parsed, expected);
    }
}

#[test]
fn test_image_format_variants() {
    let formats = [
        (r#""jpeg""#, ImageFormat::Jpeg),
        (r#""png""#, ImageFormat::Png),
        (r#""bmp""#, ImageFormat::Bmp),
    ];

    for (json_val, expected) in formats {
        let parsed: ImageFormat = serde_json::from_str(json_val).unwrap();
        assert_eq!(parsed, expected);
    }
}

// =============================================================================
// Time Sync Tests
// =============================================================================

#[test]
fn test_client_time_serialization() {
    let msg = Message::ClientTime(ClientTime {
        client_transmitted: 1_700_000_000_000_000,
    });
    let json = serde_json::to_string(&msg).unwrap();

    assert!(json.contains("\"type\":\"client/time\""));
    assert!(json.contains("\"client_transmitted\":1700000000000000"));

    // Round-trip
    let parsed: Message = serde_json::from_str(&json).unwrap();
    match parsed {
        Message::ClientTime(ct) => {
            assert_eq!(ct.client_transmitted, 1_700_000_000_000_000);
        }
        _ => panic!("Expected ClientTime"),
    }
}

#[test]
fn test_server_time_deserialization() {
    let json = r#"{
        "type": "server/time",
        "payload": {
            "client_transmitted": 1000000,
            "server_received": 1005100,
            "server_transmitted": 1005110
        }
    }"#;

    let msg: Message = serde_json::from_str(json).unwrap();
    match msg {
        Message::ServerTime(st) => {
            assert_eq!(st.client_transmitted, 1_000_000);
            assert_eq!(st.server_received, 1_005_100);
            assert_eq!(st.server_transmitted, 1_005_110);
        }
        _ => panic!("Expected ServerTime"),
    }
}

#[test]
fn test_server_time_fields_feed_clock_sync() {
    use sendspin::sync::{ClockSync, DefaultClock};
    use std::sync::Arc;

    // Simulate two sync rounds using the same field mapping
    // that message_router uses: st.client_transmitted = t1,
    // st.server_received = t2, st.server_transmitted = t3.
    let mut sync = ClockSync::new(Arc::new(DefaultClock::new()));
    assert!(!sync.is_synchronized());

    let st1 = ServerTime {
        client_transmitted: 1_000_000,
        server_received: 1_005_100,
        server_transmitted: 1_005_100,
    };
    let t4_1: i64 = 1_000_200;
    sync.update(
        st1.client_transmitted,
        st1.server_received,
        st1.server_transmitted,
        t4_1,
    );

    let st2 = ServerTime {
        client_transmitted: 2_000_000,
        server_received: 2_005_100,
        server_transmitted: 2_005_100,
    };
    let t4_2: i64 = 2_000_200;
    sync.update(
        st2.client_transmitted,
        st2.server_received,
        st2.server_transmitted,
        t4_2,
    );

    // After two rounds, the filter should be synchronized
    assert!(sync.is_synchronized());

    // Verify the offset is reasonable: server time ≈ client time + 5000µs
    let client = sync.server_to_client_micros(3_005_100);
    assert!(client.is_some());
    let diff = (client.unwrap() - 3_000_100).abs();
    assert!(diff < 50, "offset drift too large: {}", diff);
}

// =============================================================================
// Stream Artwork Config Tests
// =============================================================================

#[test]
fn test_stream_start_artwork_deserialization() {
    let json = r#"{
        "type": "stream/start",
        "payload": {
            "server_transmitted": 1000,
            "artwork": {
                "channels": [
                    {
                        "source": "album",
                        "format": "jpeg",
                        "width": 800,
                        "height": 800
                    }
                ]
            }
        }
    }"#;

    let message: Message = serde_json::from_str(json).unwrap();

    match message {
        Message::StreamStart(start) => {
            assert!(start.player.is_none());
            let artwork = start.artwork.expect("Expected artwork config");
            assert_eq!(artwork.channels.len(), 1);
            let ch = &artwork.channels[0];
            assert_eq!(ch.source, ArtworkSource::Album);
            assert_eq!(ch.format, Some(ImageFormat::Jpeg));
            assert_eq!(ch.width, Some(800));
            assert_eq!(ch.height, Some(800));
        }
        _ => panic!("Expected StreamStart"),
    }
}

#[test]
fn test_stream_start_artwork_multi_channel() {
    let json = r#"{
        "type": "stream/start",
        "payload": {
            "server_transmitted": 1000,
            "artwork": {
                "channels": [
                    { "source": "album", "format": "jpeg", "width": 800, "height": 800 },
                    { "source": "artist", "format": "png", "width": 400, "height": 400 }
                ]
            }
        }
    }"#;

    let message: Message = serde_json::from_str(json).unwrap();

    match message {
        Message::StreamStart(start) => {
            let artwork = start.artwork.expect("Expected artwork config");
            assert_eq!(artwork.channels.len(), 2);
            assert_eq!(artwork.channels[0].source, ArtworkSource::Album);
            assert_eq!(artwork.channels[1].source, ArtworkSource::Artist);
            assert_eq!(artwork.channels[1].format, Some(ImageFormat::Png));
        }
        _ => panic!("Expected StreamStart"),
    }
}

#[test]
fn test_stream_start_artwork_disabled_channel_omits_format_and_dimensions() {
    // aiosendspin omits format/width/height on channels whose source is none,
    // e.g. in the stream/start following a channel change.
    let json = r#"{
        "type": "stream/start",
        "payload": {
            "server_transmitted": 1000,
            "artwork": {
                "channels": [
                    { "source": "album", "format": "jpeg", "width": 800, "height": 800 },
                    { "source": "none" }
                ]
            }
        }
    }"#;

    let message: Message = serde_json::from_str(json).unwrap();

    let Message::StreamStart(start) = message else {
        panic!("Expected StreamStart");
    };
    let artwork = start.artwork.expect("Expected artwork config");
    assert_eq!(artwork.channels.len(), 2);
    let enabled = &artwork.channels[0];
    assert_eq!(enabled.format, Some(ImageFormat::Jpeg));
    assert_eq!(enabled.width, Some(800));
    assert_eq!(enabled.height, Some(800));
    let disabled = &artwork.channels[1];
    assert_eq!(disabled.source, ArtworkSource::None);
    assert_eq!(disabled.format, None);
    assert_eq!(disabled.width, None);
    assert_eq!(disabled.height, None);

    let serialized = serde_json::to_value(disabled).unwrap();
    assert_eq!(serialized, serde_json::json!({ "source": "none" }));
}

#[test]
fn test_stream_artwork_channel_config_roundtrip() {
    let config = StreamArtworkChannelConfig {
        source: ArtworkSource::Album,
        format: Some(ImageFormat::Jpeg),
        width: Some(256),
        height: Some(256),
    };

    let json = serde_json::to_string(&config).unwrap();
    assert!(json.contains("\"source\":\"album\""));
    assert!(json.contains("\"format\":\"jpeg\""));
    assert!(json.contains("\"width\":256"));

    let parsed: StreamArtworkChannelConfig = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed.source, ArtworkSource::Album);
    assert_eq!(parsed.width, Some(256));
}

// =============================================================================
// Deserialization Error Path Tests
// =============================================================================

#[test]
fn test_malformed_json_rejected() {
    let result = serde_json::from_str::<Message>("not valid json at all");
    assert!(result.is_err());
}

#[test]
fn test_empty_json_object_rejected() {
    let result = serde_json::from_str::<Message>("{}");
    assert!(result.is_err());
}

#[test]
fn test_unknown_message_type_rejected() {
    let json = r#"{"type": "invalid/type", "payload": {}}"#;
    let result = serde_json::from_str::<Message>(json);
    assert!(result.is_err());
}

#[test]
fn test_missing_payload_rejected() {
    let json = r#"{"type": "client/hello"}"#;
    let result = serde_json::from_str::<Message>(json);
    assert!(result.is_err());
}

#[test]
fn test_client_hello_missing_required_fields() {
    // Missing client_id, name, version, supported_roles
    let json = r#"{"type": "client/hello", "payload": {}}"#;
    let result = serde_json::from_str::<Message>(json);
    assert!(result.is_err());
}

#[test]
fn test_server_hello_missing_required_fields() {
    let json = r#"{"type": "server/hello", "payload": {"languages": []}}"#;
    let result = serde_json::from_str::<Message>(json);
    assert!(result.is_err());
}

#[test]
fn test_invalid_activity_rejected() {
    let json = r#"{"type": "server/activate", "payload": {"activities": ["invalid"]}}"#;
    let result = serde_json::from_str::<Message>(json);
    assert!(result.is_err());
}

#[test]
fn test_invalid_playback_state_rejected() {
    let result = serde_json::from_str::<PlaybackState>(r#""paused""#);
    assert!(
        result.is_err(),
        "only 'playing' and 'stopped' are valid per spec"
    );
}

#[test]
fn test_invalid_repeat_mode_rejected() {
    let result = serde_json::from_str::<RepeatMode>(r#""shuffle""#);
    assert!(result.is_err());
}

#[test]
fn test_invalid_goodbye_reason_rejected() {
    let result = serde_json::from_str::<GoodbyeReason>(r#""timeout""#);
    assert!(result.is_err());
}

#[test]
fn test_wrong_type_in_payload_field_rejected() {
    // version should be u32, not string
    let json = r#"{
        "type": "client/hello",
        "payload": {
            "client_id": "c1",
            "name": "Test",
            "version": "not_a_number",
            "supported_roles": []
        }
    }"#;
    let result = serde_json::from_str::<Message>(json);
    assert!(result.is_err());
}

#[test]
fn test_null_payload_rejected() {
    let json = r#"{"type": "client/hello", "payload": null}"#;
    let result = serde_json::from_str::<Message>(json);
    assert!(result.is_err());
}

#[test]
fn test_client_state_empty_payload_rejected() {
    // `available` is required; an empty payload is malformed.
    let json = r#"{"type": "client/state", "payload": {}}"#;
    let result = serde_json::from_str::<Message>(json);
    assert!(result.is_err());
    let json = r#"{"type": "client/state", "payload": {"available": true}}"#;
    match serde_json::from_str::<Message>(json).unwrap() {
        Message::ClientState(state) => {
            assert!(state.available);
            assert!(state.player.is_none());
        }
        _ => panic!("Expected ClientState"),
    }
}

#[test]
fn test_server_state_empty_payload_accepted() {
    // ServerState with no metadata or controller should be valid
    let json = r#"{"type": "server/state", "payload": {}}"#;
    let result = serde_json::from_str::<Message>(json);
    assert!(result.is_ok());
    match result.unwrap() {
        Message::ServerState(state) => {
            assert!(state.metadata.is_none());
            assert!(state.controller.is_none());
        }
        _ => panic!("Expected ServerState"),
    }
}

#[test]
fn test_stream_end_empty_roles_accepted() {
    let json = r#"{"type": "stream/end", "payload": {}}"#;
    let result = serde_json::from_str::<Message>(json);
    assert!(result.is_ok());
    match result.unwrap() {
        Message::StreamEnd(end) => assert!(end.roles.is_none()),
        _ => panic!("Expected StreamEnd"),
    }
}

// =============================================================================
// Deprecation & Wire Format Tests
// =============================================================================

/// Old JSON that includes `state` inside the player object (from pre-0.2.0
/// clients/servers) should still deserialize without error. The unknown field
/// is ignored since PlayerState no longer has a `state` field.
#[test]
fn test_player_state_ignores_legacy_state_field() {
    let json = r#"{
        "type": "client/state",
        "payload": {
            "available": true,
            "player": {
                "state": "error",
                "volume": 50,
                "muted": true,
                "output_delay_ms": 0,
                "required_lead_time_ms": 0,
                "min_buffer_ms": 0,
                "supported_commands": []
            }
        }
    }"#;

    let message: Message = serde_json::from_str(json).unwrap();

    match message {
        Message::ClientState(cs) => {
            assert!(cs.available);

            let player = cs.player.expect("Expected player");
            assert_eq!(player.volume, Some(50));
            assert_eq!(player.muted, Some(true));
            assert_eq!(player.output_delay_ms, 0);
            assert!(player.supported_commands.is_empty());
        }
        _ => panic!("Expected ClientState"),
    }
}

/// supported_commands roundtrip: serialize with commands, deserialize, verify.
#[test]
fn test_player_state_supported_commands_roundtrip() {
    let state = ClientState {
        artwork: None,
        available: true,
        player: Some(PlayerState {
            volume: Some(100),
            muted: Some(false),
            output_delay_ms: 0,
            required_lead_time_ms: 500,
            min_buffer_ms: 500,
            supported_commands: vec![PlayerStateCommand::SetOutputDelay],
            format: None,
        }),
    };

    let message = Message::ClientState(state);
    let json = serde_json::to_string(&message).unwrap();

    assert!(json.contains("\"supported_commands\":[\"set_output_delay\"]"));

    // Roundtrip
    let parsed: Message = serde_json::from_str(&json).unwrap();
    match parsed {
        Message::ClientState(cs) => {
            let player = cs.player.expect("Expected player");
            assert_eq!(
                player.supported_commands,
                vec![PlayerStateCommand::SetOutputDelay]
            );
        }
        _ => panic!("Expected ClientState"),
    }
}

/// ArtworkFormatRequest uses typed enums for source and format,
/// verify they serialize to the correct wire strings.
#[test]
fn test_artwork_format_request_typed_enums() {
    let request = ArtworkFormatRequest {
        channel: 0,
        source: Some(ArtworkSource::Album),
        format: Some(ImageFormat::Jpeg),
        media_width: Some(800),
        media_height: Some(800),
    };

    let json = serde_json::to_string(&request).unwrap();

    // Enums should serialize as lowercase strings, not struct representations
    assert!(
        json.contains("\"source\":\"album\""),
        "source not serialized as string: {}",
        json
    );
    assert!(
        json.contains("\"format\":\"jpeg\""),
        "format not serialized as string: {}",
        json
    );

    // Roundtrip
    let parsed: ArtworkFormatRequest = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed.source, Some(ArtworkSource::Album));
    assert_eq!(parsed.format, Some(ImageFormat::Jpeg));
    assert_eq!(parsed.channel, 0);
}

/// ArtworkFormatRequest should deserialize from wire JSON with string values
/// (this is what a real server would send).
#[test]
fn test_artwork_format_request_from_wire_json() {
    let json = r#"{
        "channel": 1,
        "source": "artist",
        "format": "png",
        "media_width": 400,
        "media_height": 400
    }"#;

    let parsed: ArtworkFormatRequest = serde_json::from_str(json).unwrap();
    assert_eq!(parsed.channel, 1);
    assert_eq!(parsed.source, Some(ArtworkSource::Artist));
    assert_eq!(parsed.format, Some(ImageFormat::Png));
    assert_eq!(parsed.media_width, Some(400));
    assert_eq!(parsed.media_height, Some(400));
}

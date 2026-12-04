use sendspin::error::Error;
use sendspin::protocol::client_builder::ProtocolClientBuilder;
use sendspin::protocol::messages::{
    ArtworkChannel, ArtworkSource, ArtworkV1Support, AudioFormatSpec, ImageFormat, PlayerState,
    PlayerStateCommand, PlayerV1Support, VisualizerDataType, VisualizerV1Support,
};
use sendspin::MemoryStore;
use std::sync::Arc;

#[test]
fn test_supported_roles_with_player_v1_support() {
    let builder = ProtocolClientBuilder::builder()
        .persistence(Arc::new(MemoryStore::new()))
        .name("Test Client".to_string())
        .player_v1_support(PlayerV1Support {
            supported_formats: vec![AudioFormatSpec {
                codec: "pcm".to_string(),
                channels: 2,
                sample_rate: 48000,
                bit_depth: 24,
            }],
            buffer_capacity: 1024,
            supported_commands: vec![],
        })
        .build();

    assert_eq!(builder.supported_roles(), &["player@v1"]);
}

#[test]
fn test_supported_roles_with_artwork_v1_support() {
    let builder = ProtocolClientBuilder::builder()
        .persistence(Arc::new(MemoryStore::new()))
        .name("Test Client".to_string())
        .artwork_v1_support(ArtworkV1Support {
            channels: vec![ArtworkChannel {
                source: ArtworkSource::Album,
                format: ImageFormat::Jpeg,
                media_width: 300,
                media_height: 300,
            }],
        })
        .build();

    assert_eq!(builder.supported_roles(), &["artwork@v1"]);
}

#[test]
fn test_supported_roles_with_metadata_role() {
    let builder = ProtocolClientBuilder::builder()
        .persistence(Arc::new(MemoryStore::new()))
        .name("Test Client".to_string())
        .metadata()
        .build();

    assert_eq!(builder.supported_roles(), &["metadata@v1"]);
    assert!(builder.player_v1_support().is_none());
}

#[test]
fn test_supported_roles_with_metadata_and_artwork() {
    let builder = ProtocolClientBuilder::builder()
        .persistence(Arc::new(MemoryStore::new()))
        .name("Test Client".to_string())
        .metadata()
        .artwork_v1_support(ArtworkV1Support {
            channels: vec![ArtworkChannel {
                source: ArtworkSource::Album,
                format: ImageFormat::Jpeg,
                media_width: 300,
                media_height: 300,
            }],
        })
        .build();

    assert_eq!(builder.supported_roles(), &["artwork@v1", "metadata@v1"]);
    assert!(builder.player_v1_support().is_none());
}

#[test]
fn test_supported_roles_with_visualizer_v1_support() {
    let builder = ProtocolClientBuilder::builder()
        .persistence(Arc::new(MemoryStore::new()))
        .name("Test Client".to_string())
        .visualizer_v1_support(VisualizerV1Support {
            types: vec![VisualizerDataType::Spectrum],
            buffer_capacity: 1024,
            rate_max: 60,
            spectrum: None,
        })
        .build();

    assert_eq!(builder.supported_roles(), &["visualizer@v1"]);
}

#[test]
fn test_supported_roles_with_multiple_supports() {
    let builder = ProtocolClientBuilder::builder()
        .persistence(Arc::new(MemoryStore::new()))
        .name("Test Client".to_string())
        .player_v1_support(PlayerV1Support {
            supported_formats: vec![AudioFormatSpec {
                codec: "pcm".to_string(),
                channels: 2,
                sample_rate: 48000,
                bit_depth: 24,
            }],
            buffer_capacity: 1024,
            supported_commands: vec![],
        })
        .artwork_v1_support(ArtworkV1Support {
            channels: vec![ArtworkChannel {
                source: ArtworkSource::Album,
                format: ImageFormat::Jpeg,
                media_width: 300,
                media_height: 300,
            }],
        })
        .visualizer_v1_support(VisualizerV1Support {
            types: vec![VisualizerDataType::Loudness],
            buffer_capacity: 1024,
            rate_max: 60,
            spectrum: None,
        })
        .controller()
        .build();

    assert_eq!(
        builder.supported_roles(),
        &["player@v1", "artwork@v1", "visualizer@v1", "controller@v1"]
    );
}

#[tokio::test]
async fn test_advertised_player_commands_require_initial_values() {
    let builder = |state: PlayerState| {
        ProtocolClientBuilder::builder()
            .persistence(Arc::new(MemoryStore::new()))
            .name("Test Client".to_string())
            .player_v1_support(PlayerV1Support {
                supported_formats: vec![],
                buffer_capacity: 1024,
                supported_commands: vec!["volume".to_string(), "mute".to_string()],
            })
            .initial_player_state(state)
            .build()
    };
    let volume_only = PlayerState {
        volume: Some(30),
        ..PlayerState::default()
    };
    let muted_only = PlayerState {
        muted: Some(false),
        ..PlayerState::default()
    };
    for state in [volume_only, muted_only] {
        assert!(matches!(
            builder(state).listen("127.0.0.1:0").await,
            Err(Error::Protocol(_))
        ));
    }
    let both = PlayerState {
        volume: Some(30),
        muted: Some(false),
        ..PlayerState::default()
    };
    assert!(builder(both).listen("127.0.0.1:0").await.is_ok());
}

#[tokio::test]
async fn test_state_advertised_commands_require_initial_values() {
    let builder = |state: PlayerState| {
        ProtocolClientBuilder::builder()
            .persistence(Arc::new(MemoryStore::new()))
            .name("Test Client".to_string())
            .player_v1_support(PlayerV1Support {
                supported_formats: vec![],
                buffer_capacity: 1024,
                supported_commands: vec![],
            })
            .initial_player_state(state)
            .build()
    };
    let missing_volume = PlayerState {
        muted: Some(false),
        supported_commands: Some(vec![PlayerStateCommand::Volume, PlayerStateCommand::Mute]),
        ..PlayerState::default()
    };
    let missing_mute = PlayerState {
        volume: Some(30),
        supported_commands: Some(vec![PlayerStateCommand::Volume, PlayerStateCommand::Mute]),
        ..PlayerState::default()
    };
    for state in [missing_volume, missing_mute] {
        assert!(matches!(
            builder(state).listen("127.0.0.1:0").await,
            Err(Error::Protocol(_))
        ));
    }
    let complete = PlayerState {
        volume: Some(30),
        muted: Some(false),
        supported_commands: Some(vec![
            PlayerStateCommand::Volume,
            PlayerStateCommand::Mute,
            PlayerStateCommand::SetOutputDelay,
        ]),
        ..PlayerState::default()
    };
    assert!(builder(complete).listen("127.0.0.1:0").await.is_ok());
}

#[tokio::test]
async fn test_read_only_volume_and_empty_commands_build() {
    // A player may report volume/muted without offering the matching
    // commands, and a player that accepts no commands needs neither value.
    for state in [
        PlayerState {
            volume: Some(30),
            muted: Some(true),
            supported_commands: Some(vec![]),
            ..PlayerState::default()
        },
        PlayerState {
            supported_commands: Some(vec![]),
            ..PlayerState::default()
        },
        PlayerState::default(),
    ] {
        let builder = ProtocolClientBuilder::builder()
            .persistence(Arc::new(MemoryStore::new()))
            .name("Test Client".to_string())
            .player_v1_support(PlayerV1Support {
                supported_formats: vec![],
                buffer_capacity: 1024,
                supported_commands: vec![],
            })
            .initial_player_state(state)
            .build();
        assert!(builder.listen("127.0.0.1:0").await.is_ok());
    }
}

#[tokio::test]
async fn test_format_preference_must_be_an_advertised_format() {
    let pcm24 = AudioFormatSpec {
        codec: "pcm".to_string(),
        channels: 2,
        sample_rate: 48000,
        bit_depth: 24,
    };
    let opus = AudioFormatSpec {
        codec: "opus".to_string(),
        channels: 2,
        sample_rate: 48000,
        bit_depth: 16,
    };
    let builder = |format: AudioFormatSpec| {
        ProtocolClientBuilder::builder()
            .persistence(Arc::new(MemoryStore::new()))
            .name("Test Client".to_string())
            .player_v1_support(PlayerV1Support {
                supported_formats: vec![pcm24.clone(), opus.clone()],
                buffer_capacity: 1024,
                supported_commands: vec![],
            })
            .initial_player_state(PlayerState {
                format: Some(format),
                ..PlayerState::default()
            })
            .build()
    };
    assert!(builder(pcm24.clone()).listen("127.0.0.1:0").await.is_ok());
    // Opus ignores bit_depth in membership, matching the spec and aiosendspin.
    assert!(builder(AudioFormatSpec {
        bit_depth: 24,
        ..opus.clone()
    })
    .listen("127.0.0.1:0")
    .await
    .is_ok());
    assert!(matches!(
        builder(AudioFormatSpec {
            bit_depth: 16,
            ..pcm24.clone()
        })
        .listen("127.0.0.1:0")
        .await,
        Err(Error::Protocol(_))
    ));
    assert!(matches!(
        builder(AudioFormatSpec {
            codec: "flac".to_string(),
            channels: 2,
            sample_rate: 48000,
            bit_depth: 24,
        })
        .listen("127.0.0.1:0")
        .await,
        Err(Error::Protocol(_))
    ));
}

#[tokio::test]
async fn test_builder_without_roles_is_rejected() {
    let builder = ProtocolClientBuilder::builder()
        .persistence(Arc::new(MemoryStore::new()))
        .name("Test Client".to_string())
        .build();
    assert!(builder.supported_roles().is_empty());
    assert!(matches!(
        builder.listen("127.0.0.1:0").await,
        Err(Error::Protocol(_))
    ));
}

#[test]
fn test_explicit_player_support_is_preserved() {
    let custom_support = PlayerV1Support {
        supported_formats: vec![AudioFormatSpec {
            codec: "opus".to_string(),
            channels: 1,
            sample_rate: 44100,
            bit_depth: 16,
        }],
        buffer_capacity: 1024,
        supported_commands: vec!["pause".to_string()],
    };

    let builder = ProtocolClientBuilder::builder()
        .persistence(Arc::new(MemoryStore::new()))
        .name("Test Client".to_string())
        .player_v1_support(custom_support.clone())
        .build();

    let support = builder
        .player_v1_support()
        .expect("should have player support");
    assert_eq!(support.supported_formats[0].codec, "opus");
    assert_eq!(support.buffer_capacity, 1024);
}

#[test]
fn test_controller_role_added_to_supported_roles() {
    let builder = ProtocolClientBuilder::builder()
        .persistence(Arc::new(MemoryStore::new()))
        .name("Test Client".to_string())
        .controller()
        .build();

    assert_eq!(builder.supported_roles(), &["controller@v1"]);
}

#[test]
fn test_controller_role_not_present_by_default() {
    let builder = ProtocolClientBuilder::builder()
        .persistence(Arc::new(MemoryStore::new()))
        .name("Test Client".to_string())
        .build();

    assert!(!builder
        .supported_roles()
        .contains(&"controller@v1".to_string()));
}

#[test]
fn test_color_role_added_to_supported_roles() {
    let builder = ProtocolClientBuilder::builder()
        .persistence(Arc::new(MemoryStore::new()))
        .name("Test Client".to_string())
        .color()
        .build();

    assert_eq!(builder.supported_roles(), &["color@v1"]);
    assert!(builder.player_v1_support().is_none());
}

#[test]
fn test_color_role_not_present_by_default() {
    let builder = ProtocolClientBuilder::builder()
        .persistence(Arc::new(MemoryStore::new()))
        .name("Test Client".to_string())
        .build();

    assert!(!builder.supported_roles().contains(&"color@v1".to_string()));
}

#[test]
fn test_color_role_combines_with_other_roles() {
    let builder = ProtocolClientBuilder::builder()
        .persistence(Arc::new(MemoryStore::new()))
        .name("Test Client".to_string())
        .metadata()
        .color()
        .build();

    assert_eq!(builder.supported_roles(), &["metadata@v1", "color@v1"]);
    assert!(builder.player_v1_support().is_none());
}

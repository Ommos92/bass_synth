use anyhow::Result;
use axum::{
    extract::{Path, State},
    response::Html,
    routing::{get, post},
    Router,
};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use fundsp::hacker32::*;
use pitch_detection::detector::mcleod::McLeodDetector;
use pitch_detection::detector::PitchDetector;
use ringbuf::traits::Split;
use ringbuf::{traits::*, HeapRb};
use std::sync::Arc;
use std::thread;

const PITCH_WINDOW_SIZE: usize = 4096;

struct AppState {
    cutoff: Shared,
    resonance: Shared,
    env_mod: Shared,
    sub_level: Shared,
    osc_shape: Shared,
    drive: Shared,
    dry: Shared,
    output: Shared,
}

fn find_supported_config(device: &cpal::Device, is_input: bool) -> Option<cpal::StreamConfig> {
    let supported_config = if is_input {
        device.supported_input_configs().ok()?.next()?.with_max_sample_rate()
    } else {
        device.supported_output_configs().ok()?.next()?.with_max_sample_rate()
    };
    Some(supported_config.config())
}

fn main() -> Result<()> {
    let host = cpal::default_host();
    
    let input_device = host.input_devices()?
        .filter(|d| d.default_input_config().is_ok() || find_supported_config(d, true).is_some())
        .find(|d| d.name().map(|n| n.to_lowercase().contains("mbox")).unwrap_or(false))
        .or_else(|| host.default_input_device())
        .expect("No input device found");

    let output_device = host.output_devices()?
        .filter(|d| d.default_output_config().is_ok() || find_supported_config(d, false).is_some())
        .find(|d| d.name().map(|n| n.to_lowercase().contains("speakers")).unwrap_or(false))
        .or(host.output_devices()?.find(|d| d.name().map(|n| n.to_lowercase().contains("mbox")).unwrap_or(false)))
        .or(host.output_devices()?.find(|d| d.name().map(|n| n.to_lowercase().contains("hp")).unwrap_or(false)))
        .or_else(|| host.default_output_device())
        .expect("No output device found");

    let input_config = input_device.default_input_config()
        .map(|c| c.into())
        .or_else(|_| find_supported_config(&input_device, true).ok_or(anyhow::anyhow!("No input config found")))?;
        
    let output_config = output_device.default_output_config()
        .map(|c| c.into())
        .or_else(|_| find_supported_config(&output_device, false).ok_or(anyhow::anyhow!("No output config found")))?;
    
    let input_sample_rate = input_config.sample_rate.0 as f64;
    let output_sample_rate = output_config.sample_rate.0 as f64;

    let mut low_latency_config = output_config.clone();
    low_latency_config.buffer_size = cpal::BufferSize::Fixed(256);

    // Default UI parameters
    let pitch_shared = shared(55.0f32); 
    let amplitude_shared = shared(0.0f32);
    
    let cutoff_shared = shared(200.0f32);
    let resonance_shared = shared(0.60f32); 
    let env_mod_shared = shared(0.80f32); 
    let sub_level_shared = shared(0.70f32); 
    let osc_shape_shared = shared(0.50f32); 
    let drive_shared = shared(1.0f32); 
    let dry_shared = shared(0.20f32);
    let output_level_shared = shared(0.80f32);

    let state = Arc::new(AppState {
        cutoff: cutoff_shared.clone(),
        resonance: resonance_shared.clone(),
        env_mod: env_mod_shared.clone(),
        sub_level: sub_level_shared.clone(),
        osc_shape: osc_shape_shared.clone(),
        drive: drive_shared.clone(),
        dry: dry_shared.clone(),
        output: output_level_shared.clone(),
    });

    let dry_synth = dry_shared.clone();
    let rb = HeapRb::<f32>::new(PITCH_WINDOW_SIZE * 8);
    let (mut rb_prod, mut rb_cons) = rb.split();
    
    let dry_rb = HeapRb::<f32>::new(PITCH_WINDOW_SIZE * 16);
    let (mut dry_prod, mut dry_cons) = dry_rb.split();

    // =============== DSP ENGINE GRAPH ===============
    let p = var(&pitch_shared);
    let sub = (p.clone() * dc(0.5)) >> square();
    let saw_osc = p.clone() >> saw();
    let sqr_osc = p.clone() >> square();
    
    // Crossfade saw -> square
    let shape_mix = var(&osc_shape_shared);
    let saw_level = dc(1.0) - shape_mix.clone();
    let main_blend = saw_osc * saw_level + sqr_osc * shape_mix;
    let raw_mix = main_blend + sub * var(&sub_level_shared);

    // Audio-rate modulated filter
    let env = var(&amplitude_shared) >> follow(0.005);
    let c_base = var(&cutoff_shared);
    let e_mod = var(&env_mod_shared);
    // Envelope drives it up to 8000Hz above base
    let cutoff = c_base + (env.clone() * e_mod * dc(8000.0));
    
    let filtered = (raw_mix | cutoff) >> moog_q(0.60);

    // Envelope VCA -> Distortion -> Master Vol
    // Hard clipping distortion feels incredibly reactive post-envelope
    let post_env = filtered * env;
    let mut synth_node = (post_env * var(&drive_shared))
        >> clip() 
        * var(&output_level_shared) 
        * dc(4.0); // Make up gain

    synth_node.set_sample_rate(output_sample_rate);

    let mut dry_buf = [0.0f32; 1];
    let output_stream = output_device.build_output_stream(
        &low_latency_config,
        move |data: &mut [f32], _: &cpal::OutputCallbackInfo| {
            for frame in data.chunks_mut(low_latency_config.channels as usize) {
                let dry_sample = if dry_cons.pop_slice(&mut dry_buf) > 0 { dry_buf[0] } else { 0.0 };
                let synth_sample = synth_node.get_mono() as f32;
                let mixed = (dry_sample * dry_synth.value()) + synth_sample;
                for channel in frame.iter_mut() {
                    *channel = mixed;
                }
            }
        },
        |err| eprintln!("Output error: {}", err),
        None,
    )?;

    let p_shared = pitch_shared.clone();
    let a_shared = amplitude_shared.clone();

    // PITCH TRACKER THREAD - HIGH OVERLAP FOR LOW LATENCY
    thread::spawn(move || {
        let mut detector = McLeodDetector::<f32>::new(PITCH_WINDOW_SIZE, PITCH_WINDOW_SIZE / 2);
        let mut window = vec![0.0f32; PITCH_WINDOW_SIZE];
        let mut last_freq = 55.0f32;
        let mut samples_since_pitch = 0;
        let mut envelope = 0.0f32;

        loop {
            let occupied = rb_cons.occupied_len();
            if occupied > 0 {
                let chunk_size = 128;
                let mut chunk = vec![0.0f32; chunk_size];
                let n = rb_cons.pop_slice(&mut chunk);
                if n > 0 {
                    let actual_chunk = &chunk[..n];
                    window.drain(0..n);
                    window.extend_from_slice(actual_chunk);
                    
                    let chunk_peak = actual_chunk.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
                    envelope = envelope * 0.5 + chunk_peak * 0.5;
                    let gated_amp = if envelope < 0.001 { 0.0 } else { envelope };
                    a_shared.set_value(gated_amp);

                    samples_since_pitch += n;
                    // Detect pitch
                    if samples_since_pitch >= 128 {
                        // For McLeod, raw un-windowed data often works better than Hanning
                        // which suppresses the critical low-end energy at the boundaries.
                        if let Some(pitch) = detector.get_pitch(&window, input_sample_rate as usize, 0.3, 0.5) {
                            let mut freq = pitch.frequency;
                            
                            // Accept pitches in normal bass guitar + harmonics bounds
                            if freq > 30.0 && freq < 800.0 {
                                // Prevent massive octave glitch jumps by slowing down response for large gaps
                                if (freq - last_freq).abs() > last_freq * 0.3 {
                                    freq = last_freq * 0.85 + freq * 0.15; // Slow glide on big jumps
                                } else {
                                    freq = last_freq * 0.3 + freq * 0.7;   // Fast track on nearby notes
                                }
                                p_shared.set_value(freq);
                                last_freq = freq;
                            }
                        }
                        samples_since_pitch = 0;
                    }
                }
            } else {
                thread::sleep(std::time::Duration::from_micros(200));
            }
        }
    });

    let input_stream = input_device.build_input_stream(
        &low_latency_config,
        move |data: &[f32], _: &cpal::InputCallbackInfo| {
            for frame in data.chunks(input_config.channels as usize) {
                let loudest_sample = frame.iter().fold(0.0f32, |m, &x| if x.abs() > m.abs() { x } else { m });
                rb_prod.push_slice(&[loudest_sample]);
                dry_prod.push_slice(&[loudest_sample]);
            }
        },
        |err| eprintln!("Input error: {}", err),
        None,
    )?;

    input_stream.play()?;
    output_stream.play()?;

    let server_state = state.clone();
    thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();

        rt.block_on(async {
            let app = Router::new()
                .route("/", get(|| async { Html(include_str!("../index.html")) }))
                .route("/set/:param/:val", post(update_param))
                .with_state(server_state);

            let listener = tokio::net::TcpListener::bind("0.0.0.0:3001").await.unwrap();
            println!(">> Web Dashboard running at http://localhost:3001");
            axum::serve(listener, app).await.unwrap();
        });
    });

    println!("ENGINE ACTIVE. Access dashboard via browser.");
    println!("Press Enter to exit...");
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;

    Ok(())
}

async fn update_param(
    Path((param, val)): Path<(String, f32)>,
    State(state): State<Arc<AppState>>,
) -> &'static str {
    match param.as_str() {
        "cutoff" => state.cutoff.set_value(val),
        "res" => state.resonance.set_value(val),
        "env" => state.env_mod.set_value(val),
        "sub" => state.sub_level.set_value(val),
        "osc" => state.osc_shape.set_value(val),
        "drive" => state.drive.set_value(val),
        "dry" => state.dry.set_value(val),
        "out" => state.output.set_value(val),
        _ => return "Unknown parameter",
    }
    "OK"
}

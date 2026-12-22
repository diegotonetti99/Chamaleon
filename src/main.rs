mod app;
mod audio;
mod camera;
mod cli;
mod export;
mod media;
mod preview;
mod recording;
mod reframe;
mod render;
mod saved;
mod source;

use std::process::ExitCode;

fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("export") => cli::run(args.split_off(1)),
        Some("-h" | "--help") => {
            println!("{}", cli::HELP);
            Ok(())
        }
        file => app::run(file.map(Into::into)),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("chamaleon: {error:#}");
            ExitCode::FAILURE
        }
    }
}

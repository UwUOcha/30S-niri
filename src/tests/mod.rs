pub(crate) use fixture::Fixture;

mod client;
mod fixture;
mod server;
mod test_input_backend;

mod animations;
mod binds;
mod color_management;
mod commit_timing;
mod floating;
mod fullscreen;
mod layer_shell;
mod output_redraw;
mod pointer_warping;
mod remove_output;
mod transactions;
mod virtual_pointer;
mod wayland_protocols;
mod window_opening;

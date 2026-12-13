//! Measure compilation per block with reusable compiler state, excluding startup.
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, types::I64};
use cranelift_codegen::{
    Context,
    control::ControlPlane,
    settings::{self, Configurable},
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use std::time::Instant;

fn main() {
    for level in ["none", "speed"] {
        let mut settings = settings::builder();
        settings.set("opt_level", level).unwrap();
        let isa = cranelift_native::builder()
            .unwrap()
            .finish(settings::Flags::new(settings))
            .unwrap();
        let mut context = Context::new();
        let mut frontend = FunctionBuilderContext::new();
        let mut durations = Vec::new();
        let mut total_bytes = 0;
        for index in 0..10_000 {
            let start = Instant::now();
            context.clear();
            context.func.signature.call_conv = isa.default_call_conv();
            context.func.signature.params.push(AbiParam::new(I64));
            context.func.signature.returns.push(AbiParam::new(I64));
            let mut builder = FunctionBuilder::new(&mut context.func, &mut frontend);
            let entry = builder.create_block();
            builder.append_block_params_for_function_params(entry);
            builder.switch_to_block(entry);
            let state = builder.block_params(entry)[0];
            let flags = MemFlagsData::trusted();
            let x0 = builder.ins().load(I64, flags, state, 0);
            let x1 = builder.ins().load(I64, flags, state, 8);
            let sum = builder.ins().iadd(x0, x1);
            let value = builder.ins().rotr_imm_u(sum, 13);
            let next = builder.ins().bxor(value, x1);
            builder.ins().store(flags, next, state, 0);
            let pc = builder.ins().iconst(I64, index * 16);
            builder.ins().return_(&[pc]);
            builder.seal_all_blocks();
            builder.finalize(isa.frontend_config());
            let code = context
                .compile(&*isa, &mut ControlPlane::default())
                .unwrap();
            total_bytes += code.code_buffer().len();
            durations.push(start.elapsed().as_nanos());
        }
        durations.sort_unstable();
        println!(
            "{level}: {} bytes, {} ns median, {} ns p95, {} ns total",
            total_bytes,
            durations[5000],
            durations[9500],
            durations.iter().sum::<u128>()
        );
    }
}

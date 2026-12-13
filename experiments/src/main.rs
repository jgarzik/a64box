//! Measure compilation per block with reusable compiler state, excluding startup.
use cranelift_codegen::ir::{AbiParam, InstBuilder, MemFlagsData, types::I64};
use cranelift_codegen::{
    Context,
    control::ControlPlane,
    settings::{self, Configurable},
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use std::time::Instant;

// SysV AMD64. Keep the sum in RAX and forward x1 in RCX.
fn native(code: &mut Vec<u8>, pc: u32) {
    code.extend_from_slice(&[
        0x48, 0x8b, 0x07, // mov rax,[rdi]
        0x48, 0x8b, 0x4f, 8, // mov rcx,[rdi+8]
        0x48, 1, 0xc8, // add rax,rcx
        0x48, 0xc1, 0xc8, 13, // ror rax,13
        0x48, 0x31, 0xc8, // xor rax,rcx
        0x48, 0x89, 7,    // mov [rdi],rax
        0xb8, // mov eax,pc
    ]);
    code.extend_from_slice(&pc.to_le_bytes());
    code.push(0xc3);
}

fn measure(name: &str, mut emit: impl FnMut(i64, &mut Vec<u8>)) {
    let mut code = Vec::with_capacity(1 << 20);
    let mut offsets = Vec::new();
    let mut times = Vec::new();
    for index in 0..10000 {
        offsets.push(code.len());
        let start = Instant::now();
        emit(index * 16, &mut code);
        times.push(start.elapsed().as_nanos());
    }
    let mut map = memmap2::MmapMut::map_anon(code.len()).unwrap();
    map.copy_from_slice(&code);
    let map = map.make_exec().unwrap();
    let mut state = [23u64, 57];
    let mut expected = state[0];
    let start = Instant::now();
    for (i, offset) in offsets.iter().enumerate() {
        // SAFETY: Both emitters produce SysV functions over two u64s.
        // Offsets come from completed blocks in the live RX mapping.
        let f: extern "C" fn(&mut [u64; 2]) -> u64 =
            unsafe { std::mem::transmute(map.as_ptr().add(*offset)) };
        assert_eq!(f(&mut state), i as u64 * 16);
        expected = expected.wrapping_add(57).rotate_right(13) ^ 57;
        assert_eq!(state, [expected, 57]);
    }
    let elapsed = start.elapsed();
    times.sort_unstable();
    println!(
        "{name}: {} bytes, {} ns median, {} ns p95, {} ns total, checked execution {elapsed:?}",
        code.len(),
        times[5000],
        times[9500],
        times.iter().sum::<u128>()
    );
}

fn main() {
    measure("native", |pc, code| native(code, pc as u32));
    for level in ["none", "speed"] {
        let mut settings = settings::builder();
        settings.set("opt_level", level).unwrap();
        let isa = cranelift_native::builder()
            .unwrap()
            .finish(settings::Flags::new(settings))
            .unwrap();
        let mut context = Context::new();
        let mut frontend = FunctionBuilderContext::new();
        measure(level, |pc, output| {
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
            let pc = builder.ins().iconst(I64, pc);
            builder.ins().return_(&[pc]);
            builder.seal_all_blocks();
            builder.finalize(isa.frontend_config());
            let code = context
                .compile(&*isa, &mut ControlPlane::default())
                .unwrap();
            output.extend_from_slice(code.code_buffer());
        });
    }
}

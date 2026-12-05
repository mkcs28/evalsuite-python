fn main() {
    let (n, m) = (1000usize, 20usize);
    let mut s = 12345u64;
    let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; (s >> 11) as f64 / (1u64 << 53) as f64 };
    let e: Vec<f64> = (0..n * m).map(|_| rnd()).collect();
    let y = vec![0.0; n];
    let mut best = std::time::Duration::MAX;
    for _ in 0..2000 {
        let t = std::time::Instant::now();
        std::hint::black_box(evalsuite_core::special::crps_ensemble(&y, &e, &[], m));
        best = best.min(t.elapsed());
    }
    println!("best {:?}", best);
}

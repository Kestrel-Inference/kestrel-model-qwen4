// SPDX-License-Identifier: Apache-2.0

use kestrel_model_qwen4::qwen4::{
    ModelError, NgramConfig, Qwen4TextConfig, build_layer_multipliers, compute_head_layout,
    find_nth_prime_after, is_prime, shift_right_ignore_eos, splitmix64,
};

const MINI_CONFIG: &str = include_str!("fixtures/qwen4_mini_config.json");
const OFFICIAL_CONFIG: &str = include_str!("fixtures/qwen4_official_config.json");

const MINI_RAW: [[u32; 8]; 4] = [
    [18327, 35785, 73317, 129993, 145093, 166047, 196921, 241769],
    [16206, 44352, 77784, 130863, 162415, 188820, 214673, 257292],
    [7815, 56280, 78678, 130794, 141069, 181949, 197338, 238655],
    [32329, 47536, 80241, 121700, 155418, 184335, 226679, 245425],
];

const MINI_EOS_RESET: [[u32; 8]; 5] = [
    [18327, 35785, 73317, 129993, 145093, 166047, 196921, 241769],
    [16206, 44352, 77784, 130863, 162415, 188820, 214673, 257292],
    [28323, 61665, 82573, 103442, 131735, 164780, 204402, 231162],
    [32412, 55933, 90018, 130604, 136409, 178441, 213719, 251190],
    [32329, 47536, 80241, 121700, 153980, 196697, 228641, 257742],
];

const MINI_EOS_REPEAT: [[u32; 8]; 6] = [
    [21613, 34476, 66125, 101275, 140644, 175248, 198517, 247654],
    [30362, 44370, 94398, 110751, 156255, 177735, 206221, 230913],
    [13135, 50569, 79635, 105252, 135166, 183541, 198913, 237991],
    [17101, 65034, 80332, 129219, 149435, 183497, 202918, 254262],
    [15366, 58718, 65886, 116444, 135684, 168970, 212539, 248064],
    [6817, 57167, 85081, 119096, 159868, 182463, 205496, 246081],
];

const MINI_SHORT1: [[u32; 8]; 1] = [[21613, 34476, 66125, 101275, 140644, 175248, 198517, 247654]];

const MINI_SHORT2: [[u32; 8]; 2] = [
    [21613, 34476, 66125, 101275, 140644, 175248, 198517, 247654],
    [11413, 56138, 66310, 124440, 136362, 175969, 200611, 232535],
];

const MINI_PACKED: [[u32; 8]; 4] = [
    [18327, 35785, 73317, 129993, 145093, 166047, 196921, 241769],
    [16206, 44352, 77784, 130863, 162415, 188820, 214673, 257292],
    [32412, 55933, 90018, 130604, 136409, 178441, 213719, 251190],
    [32329, 47536, 80241, 121700, 153980, 196697, 228641, 257742],
];

const MINI_PACKED2: [[u32; 8]; 4] = [
    [18327, 35785, 73317, 129993, 145093, 166047, 196921, 241769],
    [16206, 44352, 77784, 130863, 162415, 188820, 214673, 257292],
    [7815, 56280, 78678, 130794, 141069, 181949, 197338, 238655],
    [7264, 59688, 82308, 109699, 147127, 192366, 199460, 254469],
];

const MINI_OVERFLOW: [[u32; 8]; 4] = [
    [27040, 51555, 71762, 98973, 158390, 186641, 221547, 247141],
    [19356, 46918, 90372, 108277, 138640, 184979, 202419, 229945],
    [19850, 33174, 85234, 114912, 132585, 178842, 216204, 261896],
    [0, 36214, 75255, 102235, 135960, 167748, 217598, 249368],
];

const MINI_NEGTEST: [[u32; 8]; 4] = [
    [11097, 57651, 86668, 99307, 152511, 173085, 215673, 260222],
    [3526, 38317, 91436, 121577, 132816, 174255, 218345, 253613],
    [3526, 38317, 91436, 121577, 160007, 168445, 226577, 253866],
    [3526, 38317, 91436, 121577, 160007, 168445, 226577, 253866],
];

const MINI_CHAT_EN: [[u32; 8]; 18] = [
    [18327, 35785, 73317, 129993, 145093, 166047, 196921, 241769],
    [10618, 51072, 79257, 123466, 142017, 171740, 208815, 258812],
    [25574, 36416, 94303, 113978, 134601, 170590, 226411, 253987],
    [32499, 38206, 97447, 98416, 148232, 172691, 228334, 261984],
    [5091, 42433, 77941, 115611, 136401, 182766, 198251, 247635],
    [31940, 33235, 90518, 107182, 141107, 183678, 221091, 249443],
    [22353, 63212, 69890, 110370, 145297, 186155, 211313, 259475],
    [16979, 36712, 77297, 113060, 134280, 182673, 201330, 246100],
    [29254, 40807, 87915, 126457, 138858, 177576, 220143, 253740],
    [4018, 42918, 86325, 128101, 131271, 180290, 213312, 255455],
    [23491, 45318, 76577, 120727, 139224, 164235, 220580, 245982],
    [32045, 65421, 85109, 112151, 148863, 167740, 220057, 232976],
    [4431, 58713, 71930, 105803, 144577, 176434, 198564, 231170],
    [28821, 38211, 78849, 130933, 159976, 185843, 204749, 240287],
    [15278, 44458, 85714, 103529, 154964, 173786, 221981, 255523],
    [28461, 60217, 78889, 112092, 147719, 185236, 227273, 230710],
    [9000, 51568, 71706, 120947, 159390, 173527, 215726, 231543],
    [15278, 44458, 85714, 103529, 157608, 186694, 215238, 250284],
];

const OFFICIAL_RAW: [[u32; 16]; 4] = [
    [
        5097905, 16381525, 21449311, 37957787, 46786705, 51985063, 66657877, 76448629, 85379535,
        92528020, 103389005, 110147972, 126786392, 139840695, 147128010, 155762002,
    ],
    [
        4758940, 11890788, 26791742, 32985460, 49194779, 52107897, 62911174, 72079316, 81397744,
        98340667, 107786799, 110474918, 122960328, 137157990, 145401606, 153511543,
    ],
    [
        9161226, 10874921, 21696390, 37363563, 43074319, 54822811, 69356256, 76944837, 82585800,
        97369634, 101749362, 116552648, 122964252, 130990897, 146766546, 155928982,
    ],
    [
        6259723, 12723111, 27439337, 33525505, 49653842, 52559602, 63294307, 72452829, 80933319,
        92836577, 108572479, 110493220, 123061349, 136282525, 146672077, 158510839,
    ],
];

fn parse_config(json: &str) -> Qwen4TextConfig {
    Qwen4TextConfig::from_json_str(json).expect("parse config")
}

fn mini_ngram() -> NgramConfig {
    NgramConfig::from_text_config(&parse_config(MINI_CONFIG)).expect("mini ngram config")
}

fn official_ngram() -> NgramConfig {
    NgramConfig::from_text_config(&parse_config(OFFICIAL_CONFIG)).expect("official ngram config")
}

fn flatten<const N: usize>(rows: &[[u32; N]]) -> Vec<u32> {
    rows.iter().flat_map(|row| row.iter().copied()).collect()
}

#[test]
fn splitmix64_matches_oracle() {
    let cases = [
        (0, 16294208416658607535),
        (1, 10451216379200822465),
        (2, 10905525725756348110),
        (1234, 13478418381427711195),
        (u64::MAX, 16490336266968443936),
        (1234567890123456789, 11026200465730903474),
    ];
    for (input, expected) in cases {
        assert_eq!(splitmix64(input), expected);
    }
}

#[test]
fn primes_and_offsets_match_oracle() {
    let prime_cases = [
        (0, false),
        (1, false),
        (2, true),
        (3, true),
        (4, false),
        (5, true),
        (9, false),
        (25, false),
        (49, false),
        (97, true),
        (10000019, true),
        (160003584, false),
    ];
    for (value, expected) in prime_cases {
        assert_eq!(is_prime(value), expected, "is_prime({value})");
    }
    let nth_cases = [
        (0, 1, 2),
        (1, 1, 2),
        (10, 1, 11),
        (10, 2, 13),
        (32767, 1, 32771),
        (32767, 8, 32831),
        (9999999, 1, 10000019),
        (9999999, 16, 10000339),
    ];
    for (start, count, expected) in nth_cases {
        assert_eq!(
            find_nth_prime_after(start, count).expect("nth prime"),
            expected,
            "nth prime after {start} count {count}"
        );
    }
    assert_eq!(find_nth_prime_after(42, 0).expect("zero count"), 42);
    assert!(find_nth_prime_after(u64::MAX, 1).is_err());
}

#[test]
fn layer_multipliers_match_oracle() {
    assert_eq!(
        build_layer_multipliers(6400, 3, 0, 1234),
        vec![1412855128255163, 866971519016801, 550342021059555]
    );
    assert_eq!(
        build_layer_multipliers(248320, 3, 0, 1234),
        vec![23703573157769, 20109073645365, 8052911324071]
    );
    assert_eq!(
        build_layer_multipliers(100, 4, 2, 42),
        vec![
            67667188157991741,
            4204013899742981,
            19022840202913853,
            83753465778119031
        ]
    );
    assert_eq!(
        build_layer_multipliers(6400, 3, 1, 1234),
        vec![1385074978091441, 1178616841034257, 1399893658168669]
    );
}

#[test]
fn global_head_offsets_account_for_ple_slot() {
    let layout = compute_head_layout(3, 4, 32768, 128, 1, 640).expect("slot 1 head layout");
    assert_eq!(layout.ngram_heads, 8);
    assert_eq!(layout.head_dim_per_ngram, 80);
    assert_eq!(
        layout.head_vocab_sizes,
        vec![32833, 32839, 32843, 32869, 32887, 32909, 32911, 32917]
    );
    assert_eq!(
        layout.head_offsets,
        vec![0, 32833, 65672, 98515, 131384, 164271, 197180, 230091]
    );
    assert_eq!(layout.total_vocab_size, 263008);
    assert_eq!(layout.padded_vocab_size, 263040);

    assert!(compute_head_layout(1, 4, 32768, 128, 0, 640).is_err());
    assert!(compute_head_layout(3, 4, 32768, 128, 0, 641).is_err());
    assert!(compute_head_layout(3, 4, 32768, 0, 0, 640).is_err());
    assert!(compute_head_layout(3, 4, 0, 128, 0, 640).is_err());
}

#[test]
fn ngram_config_matches_checkpoint_metadata() {
    let mini = mini_ngram();
    assert_eq!(mini.vocab_size, 6400);
    assert_eq!(mini.ngram_size, 3);
    assert_eq!(mini.context_len, 2);
    assert_eq!(mini.heads_per_ngram, 4);
    assert_eq!(mini.ngram_heads, 8);
    assert_eq!(mini.ple_embed_dim, 640);
    assert_eq!(mini.head_dim_per_ngram, 80);
    assert_eq!(mini.ngram_vocab_size_base, 32768);
    assert_eq!(mini.make_ngram_vocab_size_divisible_by, 128);
    assert_eq!(mini.ple_layer_index, 0);
    assert_eq!(mini.seed, 1234);
    assert_eq!(mini.eos_token_id, 2);
    assert_eq!(
        mini.multipliers(),
        &[1412855128255163, 866971519016801, 550342021059555]
    );
    assert_eq!(
        mini.head_vocab_sizes,
        vec![32771, 32779, 32783, 32789, 32797, 32801, 32803, 32831]
    );
    assert_eq!(
        mini.head_offsets,
        vec![0, 32771, 65550, 98333, 131122, 163919, 196720, 229523]
    );
    assert_eq!(mini.total_vocab_size, 262354);
    assert_eq!(mini.padded_vocab_size, 262400);
    assert_eq!(mini.initial_context(), vec![2, 2]);

    let official = official_ngram();
    assert_eq!(official.ngram_heads, 16);
    assert_eq!(official.context_len, 2);
    assert_eq!(official.head_dim_per_ngram, 128);
    assert_eq!(official.eos_token_id, 248044);
    assert_eq!(official.initial_context(), vec![248044, 248044]);
    assert_eq!(
        official.multipliers(),
        &[23703573157769, 20109073645365, 8052911324071]
    );
    assert_eq!(
        official.head_vocab_sizes,
        vec![
            10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
            10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
        ]
    );
    assert_eq!(
        official.head_offsets,
        vec![
            0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960,
            90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
        ]
    );
    assert_eq!(official.total_vocab_size, 160003086);
    assert_eq!(official.padded_vocab_size, 160003584);

    let config = parse_config(MINI_CONFIG);
    assert_eq!(
        NgramConfig::for_layer(&config, 1).expect("layer 1 PLE"),
        mini
    );
    assert!(matches!(
        NgramConfig::for_layer(&config, 0),
        Err(ModelError::Config(_))
    ));
    assert!(matches!(
        NgramConfig::with_ple_slot(&config, 1),
        Err(ModelError::Config(_))
    ));
    assert_eq!(
        mini.head_rows_init(&[]).expect("empty rows"),
        (Vec::new(), vec![2, 2])
    );
}

#[test]
fn mini_row_ids_match_oracle() {
    let ngram = mini_ngram();

    let (rows, context) = ngram.head_rows_init(&[1, 100, 200, 300]).expect("raw rows");
    assert_eq!(rows, flatten(&MINI_RAW));
    assert_eq!(context, vec![200, 300]);

    let (rows, context) = ngram
        .head_rows_init(&[1, 100, 2, 200, 300])
        .expect("EOS reset rows");
    assert_eq!(rows, flatten(&MINI_EOS_RESET));
    assert_eq!(context, vec![200, 300]);

    let (rows, context) = ngram
        .head_rows_init(&[5, 2, 2, 7, 8, 9])
        .expect("repeated EOS rows");
    assert_eq!(rows, flatten(&MINI_EOS_REPEAT));
    assert_eq!(context, vec![8, 9]);

    let (rows, context) = ngram.head_rows_init(&[5]).expect("T=1 prefill");
    assert_eq!(rows, flatten(&MINI_SHORT1));
    assert_eq!(context, vec![2, 5]);

    let (rows, context) = ngram.head_rows_init(&[5, 6]).expect("T=2 prefill");
    assert_eq!(rows, flatten(&MINI_SHORT2));
    assert_eq!(context, vec![5, 6]);

    let chat = [
        1, 832, 311, 234, 1602, 2, 234, 1, 1388, 570, 811, 234, 25, 234, 234, 26, 234, 234,
    ];
    let (rows, context) = ngram.head_rows_init(&chat).expect("18-token chat rows");
    assert_eq!(rows, flatten(&MINI_CHAT_EN));
    assert_eq!(context, vec![234, 234]);

    let overflow_tokens = [7000u32, 9000, 1_000_000_000, 4_000_000_000];
    let (rows, context) = ngram
        .head_rows_init(&overflow_tokens)
        .expect("overflow rows");
    assert_eq!(rows, flatten(&MINI_OVERFLOW));
    assert_eq!(context, vec![1_000_000_000, 4_000_000_000]);

    let negtest_tokens = [1_000_000_000u32; 4];
    let (rows, context) = ngram.head_rows_init(&negtest_tokens).expect("negtest rows");
    assert_eq!(rows, flatten(&MINI_NEGTEST));
    assert_eq!(context, vec![1_000_000_000, 1_000_000_000]);
}

#[test]
fn continuation_matches_two_step_cache_oracle() {
    let ngram = mini_ngram();
    let (prefill_rows, context) = ngram.head_rows_init(&[1, 100]).expect("prefill");
    assert_eq!(prefill_rows, flatten(&MINI_RAW[..2]));
    assert_eq!(context, vec![1, 100]);

    let (decode_rows, updated) = ngram.head_rows(&[200], &context).expect("decode");
    assert_eq!(decode_rows, flatten(&MINI_RAW[2..3]));
    assert_eq!(updated, vec![100, 200]);
    assert_eq!(
        ngram.head_rows(&[200], &[1, 100]).expect("single step"),
        (flatten(&MINI_RAW[2..3]), vec![100, 200])
    );
    assert_eq!(
        ngram
            .head_rows(&[200, 300], &[1, 100])
            .expect("two-token continuation"),
        (flatten(&MINI_RAW[2..]), vec![200, 300])
    );
}

#[test]
fn packed_seq_idx_matches_oracle() {
    let ngram = mini_ngram();
    let (rows, context) = ngram
        .head_rows_with_seq_idx(&[1, 100, 200, 300], &[2, 2], Some(&[0, 0, 1, 1]))
        .expect("packed");
    assert_eq!(rows, flatten(&MINI_PACKED));
    assert_eq!(context, vec![200, 300]);

    let (rows, context) = ngram
        .head_rows_with_seq_idx(&[1, 100, 200, 300], &[2, 2], Some(&[0, 0, 0, 1]))
        .expect("packed tail");
    assert_eq!(rows, flatten(&MINI_PACKED2));
    assert_eq!(context, vec![200, 300]);

    assert!(matches!(
        ngram.head_rows_with_seq_idx(&[1, 100], &[2, 2], Some(&[0])),
        Err(ModelError::InvalidInput(_))
    ));
}

#[test]
fn official_row_ids_match_oracle() {
    let ngram = official_ngram();
    let (rows, context) = ngram
        .head_rows_init(&[1, 100, 200, 300])
        .expect("official raw rows");
    assert_eq!(rows, flatten(&OFFICIAL_RAW));
    assert_eq!(context, vec![200, 300]);

    let (rows, updated) = ngram.head_rows(&[200], &[1, 100]).expect("official decode");
    assert_eq!(rows, flatten(&OFFICIAL_RAW[2..3]));
    assert_eq!(updated, vec![100, 200]);
}

#[test]
fn shift_right_ignore_eos_and_input_validation() {
    let tokens = [1, 100, 2, 200, 300];
    assert_eq!(shift_right_ignore_eos(&tokens, 0, 2), tokens);
    assert_eq!(
        shift_right_ignore_eos(&tokens, 1, 2),
        vec![2, 1, 100, 2, 200]
    );
    assert_eq!(shift_right_ignore_eos(&tokens, 2, 2), vec![2, 2, 1, 2, 2]);
    assert_eq!(shift_right_ignore_eos(&tokens, 10, 2), vec![2; 5]);

    let ngram = mini_ngram();
    assert!(matches!(
        ngram.head_rows(&[1], &[2]),
        Err(ModelError::InvalidInput(_))
    ));
    assert!(matches!(
        ngram.head_rows(&[1], &[2, 2, 2]),
        Err(ModelError::InvalidInput(_))
    ));
    let (rows, context) = ngram.head_rows(&[], &[2, 2]).expect("empty current tokens");
    assert!(rows.is_empty());
    assert_eq!(context, vec![2, 2]);
}

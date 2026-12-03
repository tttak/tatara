//! Gikou v2.0.2 native four-lane table addresses (units: 16-byte packs).
use shogi_format::{Color, PieceType, ShogiBoard};
use std::sync::LazyLock;

pub const PSQ: usize = 2110;
pub const KP: usize = 4; // 16 material i32s
pub const PP: usize = KP + 81 * PSQ;
const CONTROL: usize = PP + PSQ * PSQ;
const SAFETY: usize = CONTROL + 2 * 81 * (81 * 512);
const SLIDER: usize = SAFETY + 256 * 8 * 32 * 16;
const THREAT: usize = SLIDER + 3 * 2 * 81 * 81 * 81;
pub const TEMPO: usize = THREAT + 3 * 81 * 81 * 32;
pub const WORDS: usize = (TEMPO + 1) * 4;
pub const MAX_TERMS: usize = 1088;
const MAP: [usize; 15] = [0, 1, 2, 3, 4, 6, 7, 5, 8, 9, 10, 11, 12, 14, 15];
// NE, E, SE, N, S, NW, W, SW in the first player's coordinates.
const DIR: [(i32, i32); 8] = [
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
];
const HAND: [(PieceType, usize); 7] = [
    (PieceType::Pawn, 18),
    (PieceType::Lance, 4),
    (PieceType::Knight, 4),
    (PieceType::Silver, 4),
    (PieceType::Gold, 4),
    (PieceType::Bishop, 2),
    (PieceType::Rook, 2),
];

static BOARD_ID: LazyLock<[[u16; 81]; 32]> = LazyLock::new(|| {
    let mut table = [[u16::MAX; 81]; 32];
    let mut next = 76;
    for (code, row) in table.iter_mut().enumerate() {
        let kind = code % 16;
        if matches!(kind, 0 | 8 | 13) {
            continue;
        }
        for (sq, id) in row.iter_mut().enumerate() {
            let rank = if code < 16 { sq % 9 } else { 8 - sq % 9 };
            if ((kind == 1 || kind == 2) && rank == 0) || (kind == 3 && rank < 2) {
                continue;
            }
            *id = next;
            next += 1;
        }
    }
    assert_eq!(usize::from(next), PSQ);
    table
});

fn step(sq: usize, dx: i32, dy: i32) -> Option<usize> {
    let (x, y) = ((sq / 9) as i32 + dx, (sq % 9) as i32 + dy);
    if (0..9).contains(&x) && (0..9).contains(&y) {
        Some((9 * x + y) as usize)
    } else {
        None
    }
}

fn emit(terms: &mut Vec<i32>, id: usize, white: bool) {
    let n = (id + 1) as i32;
    terms.push(if white { -n } else { n });
}

/// Signed addresses. White KP flips the first three lanes, white safety/slider
/// entries flip the value lanes only; both tempo lanes keep their sign.
pub fn extract(pos: &ShogiBoard, terms: &mut Vec<i32>) -> Result<(), String> {
    terms.clear();
    let mut board = [0usize; 81];
    let mut kings = [81; 2];
    let mut pieces = Vec::with_capacity(38);
    for (sq, p) in pos.board.iter().enumerate().filter(|(_, p)| p.is_some()) {
        let c = p.color as usize;
        let kind = MAP[p.piece_type as usize];
        let code = 16 * c + kind;
        board[sq] = code;
        if kind == 8 {
            if kings[c] != 81 {
                return Err("duplicate king".into());
            }
            kings[c] = sq;
        } else {
            let a = BOARD_ID[code][sq];
            let b = BOARD_ID[code ^ 16][80 - sq];
            if a == u16::MAX || b == u16::MAX {
                return Err("immobile unpromoted piece".into());
            }
            pieces.push((a as usize, b as usize));
        }
    }
    if kings.contains(&81) {
        return Err("both kings required".into());
    }
    let mut hands = [0usize; 2];
    for color in [Color::Black, Color::White] {
        let c = color as usize;
        let mut offset = 0;
        for (i, (pt, capacity)) in HAND.iter().enumerate() {
            let n = pos.hand(color).count(*pt) as usize;
            if n > *capacity {
                return Err("invalid hand count".into());
            }
            if n > 0 {
                hands[c] |= 1 << (i + 1);
            }
            for j in 0..n {
                pieces.push((38 * c + offset + j, 38 * (1 - c) + offset + j));
            }
            offset += capacity;
        }
    }
    if pieces.len() > 38 {
        return Err("more than 38 non-king pieces".into());
    }
    for (i, &(a, b)) in pieces.iter().enumerate() {
        emit(terms, KP + kings[0] * PSQ + a, false);
        emit(terms, KP + (80 - kings[1]) * PSQ + b, true);
        // Gikou's full evaluator includes the diagonal. Incremental evaluation
        // also requires PP[i][j] and PP[j][i] to be identical.
        for &(other, _) in &pieces[..=i] {
            emit(terms, PP + a.max(other) * PSQ + a.min(other), false);
        }
    }
    let mut attacks = [[0usize; 81]; 2];
    for (from, &code) in board.iter().enumerate().filter(|(_, code)| **code != 0) {
        let (c, kind) = (code / 16, code % 16);
        let forward = if c == 0 { -1 } else { 1 };
        if kind == 3 {
            for dx in [-1, 1] {
                if let Some(s) = step(from, dx, 2 * forward) {
                    attacks[c][s] += 1;
                }
            }
            continue;
        }
        for (dx, dy) in DIR {
            let diagonal = dx != 0 && dy != 0;
            let ray = match kind {
                2 if dx == 0 && dy == forward => Some(2),
                6 | 14 if diagonal => Some(1),
                7 | 15 if !diagonal => Some(0),
                _ => None,
            };
            let short = match kind {
                1 => dx == 0 && dy == forward,
                4 => diagonal || (dx == 0 && dy == forward),
                5 | 9..=12 => !diagonal || dy == forward,
                8 => true,
                14 => !diagonal,
                15 => diagonal,
                _ => false,
            };
            if ray.is_none() && !short {
                continue;
            }
            let mut end = from;
            while let Some(to) = step(end, dx, dy) {
                attacks[c][to] += 1;
                end = to;
                if ray.is_none() || board[to] != 0 {
                    break;
                }
            }
            if let Some(group) = ray.filter(|_| end != from) {
                let norm = |s: usize| if c == 0 { s } else { 80 - s };
                let path = norm(from) * 81 + norm(end);
                for side in 0..2 {
                    emit(
                        terms,
                        SLIDER + ((group * 2 + side) * 81 + norm(kings[c ^ side])) * 81 * 81 + path,
                        c == 1,
                    );
                }
                let victim = if c == 1 && board[end] != 0 {
                    board[end] ^ 16
                } else {
                    board[end]
                };
                emit(
                    terms,
                    THREAT + ((group * 81 + norm(kings[1 - c])) * 81 + norm(end)) * 32 + victim,
                    c == 1,
                );
            }
        }
    }
    for (sq, &code) in board.iter().enumerate() {
        let idx = sq * 512 + attacks[1][sq].min(3) * 128 + attacks[0][sq].min(3) * 32 + code;
        for (c, &king) in kings.iter().enumerate() {
            emit(terms, CONTROL + (81 * c + king) * 81 * 512 + idx, false);
        }
    }
    for (c, &king) in kings.iter().enumerate() {
        let own = if c == 0 { king } else { 80 - king };
        let hand = hands[1 - c] | usize::from(own == 8 || own == 80);
        for (dir, (mut dx, mut dy)) in DIR.into_iter().enumerate() {
            if own / 9 < 4 {
                dx = -dx;
            }
            if c == 1 {
                dx = -dx;
                dy = -dy;
            }
            let (piece, attack, defend) = match step(king, dx, dy) {
                None => (16, 0, 0),
                Some(s) => (
                    if c == 1 && board[s] != 0 {
                        board[s] ^ 16
                    } else {
                        board[s]
                    },
                    attacks[1 - c][s].min(3),
                    attacks[c][s].saturating_sub(1).min(3),
                ),
            };
            emit(
                terms,
                SAFETY + (((hand * 8 + dir) * 32 + piece) * 4 + attack) * 4 + defend,
                c == 1,
            );
        }
    }
    emit(terms, TEMPO, false);
    if terms.len() > MAX_TERMS {
        return Err("feature count exceeds GPU row capacity".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_piece_square_ids_cover_exactly_the_board_slots() {
        let mut ids: Vec<_> = BOARD_ID
            .iter()
            .flatten()
            .copied()
            .filter(|&id| id != u16::MAX)
            .collect();
        ids.sort_unstable();
        assert_eq!(ids, (76..2110u16).collect::<Vec<_>>());
        assert_eq!(BOARD_ID[1][0], u16::MAX);
        assert_eq!(BOARD_ID[1][1], 76);
        assert_eq!(BOARD_ID[17][8], u16::MAX);
        assert_eq!(BOARD_ID[3][1], u16::MAX);
        assert_eq!(MAP[PieceType::Gold as usize], 5);
        assert_eq!(MAP[PieceType::Bishop as usize], 6);
        assert_eq!(MAP[PieceType::Rook as usize], 7);
    }

    #[test]
    fn full_native_layout_and_gpu_row_capacity() {
        assert_eq!(WORDS * 4, 259_336_912);
        // 38 non-kings, 2 rooks, 2 bishops and 4 lances at most.
        let sliders = (2 * 4 + 2 * 4 + 4) * 3;
        let max = 38 * 2 + 38 * 39 / 2 + 81 * 2 + 8 * 2 + sliders + 1;
        assert!(max <= MAX_TERMS);
    }
}

//! Observation encoding. Everything is from the acting player's point of view and
//! uses only information visible to that player (own hand + public history).
//! Relative seats: 0 = self, 1 = next (opponent), 2 = partner, 3 = previous (opponent).

use crate::cards::*;
use crate::game::*;
use crate::moves::*;

/// State and action features up to v1.15. Since v1.16 the engine appends straight-flush
/// features after them (`SF_DIM` bits of the hand, and for an action also what it breaks);
/// a network reads only as many leading features as its first layer takes, so older models
/// play exactly as before.
pub const STATE_DIM_V1: usize = 1550;
pub const ACTION_DIM_V1: usize = 413;
/// Straight-flush summary of a hand (see `W::sf`).
pub const SF_DIM: usize = 26;
pub const STATE_DIM: usize = STATE_DIM_V1 + SF_DIM;
/// Moves of history encoded for every decision (a round has about 80 incl. passes, at most
/// ~115). Each network reads only the most recent `hist_len` of them (24 before v1.12), so
/// older models play exactly as before.
pub const HIST_LEN: usize = 128;
pub const HIST_DIM: usize = 140;
pub const ACTION_DIM: usize = ACTION_DIM_V1 + SF_DIM + 6 + 1;
/// Training-only label: the hands of the other three players (108 bits each).
pub const HIDDEN_DIM: usize = 324;

struct W<'a> {
    v: &'a mut [u8],
    o: usize,
}

impl<'a> W<'a> {
    #[inline]
    fn onehot(&mut self, n: usize, i: usize) {
        if i < n {
            self.v[self.o + i] = 1;
        }
        self.o += n;
    }
    #[inline]
    fn flag(&mut self, b: bool) {
        self.v[self.o] = b as u8;
        self.o += 1;
    }
    fn cards108(&mut self, h: &Hand) {
        for t in 0..54 {
            let c = h[t];
            if c >= 1 {
                self.v[self.o + 2 * t] = 1;
            }
            if c >= 2 {
                self.v[self.o + 2 * t + 1] = 1;
            }
        }
        self.o += 108;
    }
    fn cards108_list(&mut self, cards: &[u8]) {
        let h = hand_from_cards(cards);
        self.cards108(&h);
    }
    /// 15 strength buckets x 8 thermometer + 2 bits wild count.
    fn strength_thermo(&mut self, h: &Hand, level: u8) {
        let wt = wild_type(level) as usize;
        let mut cnt = [0u8; 15];
        for t in 0..54 {
            if t == wt {
                continue;
            }
            cnt[sidx(rank_of(t as u8), level) as usize] += h[t];
        }
        for (i, &c) in cnt.iter().enumerate() {
            for k in 0..8u8 {
                if c > k {
                    self.v[self.o + i * 8 + k as usize] = 1;
                }
            }
        }
        self.o += 120;
        let w = h[wt];
        self.flag(w >= 1);
        self.flag(w >= 2);
    }
    /// Straight flushes of a hand (`SF_DIM` = 26 bits): how many of the 40 windows (4 suits x
    /// 10 starts, A low to 10 high) are complete with natural cards (thermometer, 3 bits), need
    /// one wild card that the hand has (2 bits) or two (1 bit); the start of the highest
    /// natural one (one-hot 10) and of the highest one the wild cards can complete (one-hot 10).
    /// The counting / ranking features above do not show suits, so without these the network
    /// barely sees a straight flush that is still in the hand.
    fn sf(&mut self, h: &Hand, level: u8) {
        let s = SfScan::new(h, level);
        let (mut nat, mut one, mut two) = (0u8, 0u8, 0u8);
        let (mut best_nat, mut best_any) = (None, None);
        for p in 0..10 {
            for suit in 0..4 {
                let m = s.missing[suit][p];
                if m == 0 {
                    nat += 1;
                    best_nat = Some(p);
                } else if m == 1 && s.w >= 1 {
                    one += 1;
                } else if m == 2 && s.w >= 2 {
                    two += 1;
                }
                if m <= s.w {
                    best_any = Some(p);
                }
            }
        }
        for k in 0..3 {
            self.flag(nat > k);
        }
        self.flag(one >= 1);
        self.flag(one >= 2);
        self.flag(two >= 1);
        self.onehot(10, best_nat.unwrap_or(10));
        self.onehot(10, best_any.unwrap_or(10));
    }
}

/// The straight-flush summary of a hand (`SF_DIM` bits, as in the state encoding).
pub fn sf_bits(h: &Hand, level: u8, out: &mut [u8]) {
    out[..SF_DIM].fill(0);
    let mut w = W { v: &mut out[..SF_DIM], o: 0 };
    w.sf(h, level);
}

/// `strength_thermo` of a hand (122 bits) followed, with `sf`, by its straight-flush summary;
/// returns the number of bits written.
pub fn hand_bits(h: &Hand, level: u8, sf: bool, out: &mut [u8]) -> usize {
    let n = 122 + if sf { SF_DIM } else { 0 };
    out[..n].fill(0);
    let mut w = W { v: &mut out[..n], o: 0 };
    w.strength_thermo(h, level);
    if sf {
        w.sf(h, level);
    }
    n
}

/// Cards missing from every straight-flush window of a hand (wild cards not counted as cards
/// of their rank, as in `moves::Info`), and the number of wild cards.
pub struct SfScan {
    /// [suit][start position 0..10 (0 = A low)]
    pub missing: [[u8; 10]; 4],
    pub w: u8,
}

impl SfScan {
    pub fn new(h: &Hand, level: u8) -> SfScan {
        let wt = wild_type(level) as usize;
        let mut missing = [[0u8; 10]; 4];
        for (suit, row) in missing.iter_mut().enumerate() {
            for (p, m) in row.iter_mut().enumerate() {
                for i in 0..5u8 {
                    let t = ctype(seq_rank(p as u8 + i), suit as u8) as usize;
                    if t == wt || h[t] == 0 {
                        *m += 1;
                    }
                }
            }
        }
        SfScan { missing, w: h[wt] }
    }

    /// Windows that are complete with natural cards / that the wild cards can complete.
    pub fn counts(&self) -> (u8, u8) {
        let (mut nat, mut reach) = (0u8, 0u8);
        for row in &self.missing {
            for &m in row {
                nat += (m == 0) as u8;
                reach += (m <= self.w) as u8;
            }
        }
        (nat, reach)
    }
}

#[inline]
fn rel(me: u8, other: u8) -> usize {
    ((other + 4 - me) & 3) as usize
}

pub fn unseen(g: &Game, me: u8) -> Hand {
    let mut u = [2u8; 54];
    for t in 0..54 {
        let mut known = g.hands[me as usize][t];
        for p in 0..4 {
            known += g.played[p][t];
        }
        u[t] = u[t].saturating_sub(known);
    }
    u
}

pub fn encode_state(g: &Game, me: u8, out: &mut [u8]) {
    debug_assert_eq!(out.len(), STATE_DIM);
    out.fill(0);
    let lv = g.level;
    let hand = &g.hands[me as usize];
    let mut w = W { v: out, o: 0 };
    w.cards108(hand);
    w.strength_thermo(hand, lv);
    let u = unseen(g, me);
    w.cards108(&u);
    w.strength_thermo(&u, lv);
    for r in 1..4u8 {
        let p = (me + r) & 3;
        w.cards108(&g.played[p as usize]);
    }
    for r in 1..4u8 {
        let p = (me + r) & 3;
        w.onehot(28, hand_count(&g.hands[p as usize]) as usize);
    }
    w.onehot(28, hand_count(hand) as usize);
    let my_team = team(me) as usize;
    w.onehot(13, lv as usize);
    w.onehot(13, g.team_level[my_team] as usize);
    w.onehot(13, g.team_level[1 - my_team] as usize);
    let banker = if g.banker < 0 { 0 } else if g.banker as usize == my_team { 1 } else { 2 };
    w.onehot(3, banker);
    for r in 0..4u8 {
        let p = (me + r) & 3;
        let place = g.finished.iter().position(|&x| x == p).map(|i| i + 1).unwrap_or(0);
        w.onehot(4, place);
    }
    // trick
    w.flag(g.is_leading());
    match &g.last_move {
        Some(m) => {
            w.cards108_list(&m.cards);
            w.onehot(NUM_KINDS, m.kind as usize);
            w.onehot(16, m.key as usize);
            w.onehot(11, m.cards.len());
            w.onehot(4, rel(me, g.last_player));
        }
        None => {
            w.o += 108 + NUM_KINDS + 16 + 11 + 4;
        }
    }
    w.onehot(4, (g.passes as usize).min(3));
    // tribute info
    for r in 0..4u8 {
        let p = (me + r) & 3;
        let mut given = [0u8; 54];
        let mut recv = [0u8; 54];
        for t in &g.tribute {
            if t.from == p {
                given[t.card as usize] = 1;
            }
            if t.to == p {
                recv[t.card as usize] = 1;
            }
        }
        w.v[w.o..w.o + 54].copy_from_slice(&given);
        w.o += 54;
        w.v[w.o..w.o + 54].copy_from_slice(&recv);
        w.o += 54;
    }
    w.flag(g.phase == Phase::Return);
    w.flag(g.anti_tribute);
    w.onehot(3, g.a_fail[my_team].min(2) as usize);
    w.onehot(3, g.a_fail[1 - my_team].min(2) as usize);
    debug_assert_eq!(w.o, STATE_DIM_V1);
    // v1.16: straight flushes still in the hand (private, like the hand bits at the start)
    w.sf(hand, lv);
    debug_assert_eq!(w.o, STATE_DIM);
}

/// The hands of the other three players (next, partner, previous), 108 bits each. Never an
/// input of the playing network: only the target of an auxiliary prediction during training.
pub fn encode_hidden(g: &Game, me: u8, out: &mut [u8]) {
    debug_assert_eq!(out.len(), HIDDEN_DIM);
    out.fill(0);
    let mut w = W { v: out, o: 0 };
    for r in 1..4u8 {
        let p = (me + r) & 3;
        w.cards108(&g.hands[p as usize]);
    }
}

pub fn encode_history(g: &Game, me: u8, out: &mut [u8]) {
    debug_assert_eq!(out.len(), HIST_LEN * HIST_DIM);
    out.fill(0);
    let n = g.history.len();
    let take = n.min(HIST_LEN);
    for i in 0..take {
        let (p, m) = &g.history[n - take + i];
        let slot = HIST_LEN - take + i;
        let o = slot * HIST_DIM;
        let mut w = W { v: &mut out[o..o + HIST_DIM], o: 0 };
        w.cards108_list(&m.cards);
        w.onehot(NUM_KINDS, m.kind as usize);
        w.onehot(16, m.key as usize);
        w.onehot(4, rel(me, *p));
    }
}

pub fn encode_action(g: &Game, me: u8, m: &Move, out: &mut [u8]) {
    debug_assert_eq!(out.len(), ACTION_DIM);
    out.fill(0);
    let lv = g.level;
    let hand = &g.hands[me as usize];
    let mut after = *hand;
    for &c in &m.cards {
        after[c as usize] = after[c as usize].saturating_sub(1);
    }
    let mut w = W { v: out, o: 0 };
    w.cards108_list(&m.cards);
    w.onehot(NUM_KINDS, m.kind as usize);
    w.onehot(16, m.key as usize);
    w.onehot(11, m.cards.len());
    w.onehot(3, m.nwild(lv) as usize);
    w.strength_thermo(&after, lv);
    w.cards108(&after);
    let left = hand_count(&after) as usize;
    w.onehot(28, left);
    w.flag(m.kind != Kind::Tribute && !m.is_pass() && left == 0);
    // bombs broken by a non-bomb move
    let mut broken = 0usize;
    if !m.is_bomb() && !m.is_pass() && m.kind != Kind::Tribute {
        let wild = wild_type(lv);
        let mut ranks = 0u16;
        for &card in &m.cards {
            if card >= SJ || card == wild {
                continue;
            }
            let rank = rank_of(card);
            let bit = 1 << rank;
            if ranks & bit != 0 {
                continue;
            }
            ranks |= bit;
            let types = (0..4).map(|suit| ctype(rank, suit)).filter(|&t| t != wild);
            let before: u8 = types.clone().map(|t| hand[t as usize]).sum();
            let left: u8 = types.map(|t| after[t as usize]).sum();
            if before >= 4 && left < 4 {
                broken += 1;
            }
        }
    }
    w.onehot(4, broken.min(3));
    debug_assert_eq!(w.o, ACTION_DIM_V1);
    // v1.16: straight flushes left after the move, and how many it breaks: windows that were
    // complete with natural cards and are not any more, and windows the wild cards could
    // complete before and cannot after (the bomb-breaking bits above only see 4+ of a rank)
    w.sf(&after, lv);
    let (nat0, reach0) = if m.is_pass() { (0, 0) } else { SfScan::new(hand, lv).counts() };
    let (nat1, reach1) = if m.is_pass() { (0, 0) } else { SfScan::new(&after, lv).counts() };
    w.onehot(3, nat0.saturating_sub(nat1).min(2) as usize);
    w.onehot(3, reach0.saturating_sub(reach1).min(2) as usize);
    // the move is a straight flush although a 4- or 5-card bomb is legal too (and would leave
    // the straight flush, which beats those, in the hand)
    w.flag(m.kind == Kind::StraightFlush
        && g.phase == Phase::Play
        && legal_moves(hand, lv, g.last_move.as_ref()).iter().any(|b| b.kind == Kind::Bomb && b.cards.len() <= 5));
    debug_assert_eq!(w.o, ACTION_DIM);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hand(cards: &[u8]) -> Hand {
        hand_from_cards(cards)
    }

    /// suit: 0 = spades, 1 = hearts, 2 = clubs, 3 = diamonds; rank 0 = '2' .. 12 = 'A'
    fn c(rank: u8, suit: u8) -> u8 {
        ctype(rank, suit)
    }

    #[test]
    fn straight_flush_summary() {
        let level = 0; // playing 2: the wild card is the 2 of hearts
        let mut b = [0u8; SF_DIM];
        // natural diamond 4-8 (ranks 2..6): one complete window, start position 3 (= '4')
        let h = hand(&[c(2, 3), c(3, 3), c(4, 3), c(5, 3), c(6, 3), c(10, 0)]);
        sf_bits(&h, level, &mut b);
        assert_eq!(&b[..6], &[1, 0, 0, 0, 0, 0]);
        assert_eq!(b[6 + 3], 1, "best natural start");
        assert_eq!(b[16 + 3], 1, "best reachable start");
        // the same with the 8 replaced by the wild card: diamond 3-7 and 4-8 each need one wild card
        let h = hand(&[c(2, 3), c(3, 3), c(4, 3), c(5, 3), c(0, 1)]);
        sf_bits(&h, level, &mut b);
        assert_eq!(&b[..6], &[0, 0, 0, 1, 1, 0]);
        assert!(b[6..16].iter().all(|&x| x == 0), "no natural straight flush");
        assert!(b[16..26].iter().any(|&x| x == 1));
        // a plain straight (mixed suits) has none
        let h = hand(&[c(2, 0), c(3, 2), c(4, 1), c(5, 3), c(6, 0)]);
        sf_bits(&h, level, &mut b);
        assert!(b.iter().all(|&x| x == 0));
    }

    #[test]
    fn action_marks_broken_straight_flush() {
        let mut g = Game::new(5, Rules::default());
        g.level = 0;
        g.phase = Phase::Play;
        g.current = 0;
        g.last_move = None;
        let sf = [c(6, 3), c(7, 3), c(8, 3), c(9, 3), c(10, 3)]; // diamond 8-Q
        let mut cards = sf.to_vec();
        cards.extend([c(1, 0), c(11, 0)]);
        g.hands[0] = hand(&cards);
        let mut a = [0u8; ACTION_DIM];
        // leading the diamond 9 breaks the straight flush
        encode_action(&g, 0, &Move::new(Kind::Single, 7, vec![c(7, 3)]), &mut a);
        let brk = ACTION_DIM_V1 + SF_DIM;
        assert_eq!(&a[brk..brk + 3], &[0, 1, 0], "one natural window broken");
        // leading the spade 3 breaks nothing
        encode_action(&g, 0, &Move::new(Kind::Single, 1, vec![c(1, 0)]), &mut a);
        assert_eq!(&a[brk..brk + 3], &[1, 0, 0]);
        assert_eq!(a[ACTION_DIM_V1], 1, "the straight flush is still in the hand afterwards");
    }

    #[test]
    fn action_marks_straight_flush_a_smaller_bomb_could_replace() {
        let mut g = Game::new(5, Rules::default());
        g.level = 0;
        g.phase = Phase::Play;
        g.current = 0;
        let sf = vec![c(6, 3), c(7, 3), c(8, 3), c(9, 3), c(10, 3)]; // diamond 8-Q
        let four = [c(3, 0), c(3, 1), c(3, 2), c(3, 3)]; // 5555
        let find = |cards: &[u8], kind: Kind| {
            legal_moves(&hand(cards), 0, None).into_iter().find(|m| m.kind == kind).unwrap()
        };
        let play_sf = find(&sf, Kind::StraightFlush);
        let mut a = [0u8; ACTION_DIM];
        let mut cards = sf.clone();
        cards.extend(four);
        g.hands[0] = hand(&cards);
        // leading, and answering the spade ace: 5555 would do as well
        g.last_move = None;
        encode_action(&g, 0, &play_sf, &mut a);
        assert_eq!(a[ACTION_DIM - 1], 1);
        g.last_move = Some(find(&[c(12, 0)], Kind::Single));
        encode_action(&g, 0, &play_sf, &mut a);
        assert_eq!(a[ACTION_DIM - 1], 1);
        encode_action(&g, 0, &find(&four, Kind::Bomb), &mut a);
        assert_eq!(a[ACTION_DIM - 1], 0, "only straight flushes are marked");
        // answering 9999, which 5555 does not beat
        g.last_move = Some(find(&[c(7, 0), c(7, 1), c(7, 2), c(7, 0)], Kind::Bomb));
        encode_action(&g, 0, &play_sf, &mut a);
        assert_eq!(a[ACTION_DIM - 1], 0);
        // no other bomb in the hand
        g.hands[0] = hand(&sf);
        g.last_move = None;
        encode_action(&g, 0, &play_sf, &mut a);
        assert_eq!(a[ACTION_DIM - 1], 0);
    }
}

r"""
Three and four dancers, and who of the people in view plays (native/tracking/player_gate.hpp, hide_bodies.hpp,
multi_body_tracker.hpp), piece by piece with scripted people (native/skalitz_cpp/parity/players_feed.hpp), plus the service
in synthetic mode with the rule switched on. Nothing here touches the PS4 Camera or the installed service.
"""
from __future__ import annotations

import os
import unittest

from tests.test_multi_body import _SyntheticService, _run_feed
from tests.test_native_service import _ensure_native_built
from tests.test_skalitz_parity import _build_parity_cli


@unittest.skipUnless(os.name == "nt", "Native Windows runtime tests only run on Windows")
class TestPlayerGate(unittest.TestCase):
    """parity_cli --test-player-gate: [seconds, person, player number] at every change; number 0 = only watches, -1 = gone."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.scenes = _run_feed(_build_parity_cli(), "--test-player-gate", [0])

    def _numbers(self, scene: str, person: int) -> list[tuple[float, int]]:
        return [(t, n) for t, who, n in self.scenes[scene]["changes"] if who == person]

    def test_first_person_plays_at_once(self):
        self.assertEqual(self._numbers("alone", 0), [(0.0, 1)])

    def test_somebody_on_the_sofa_never_plays(self):
        self.assertEqual(self._numbers("sofa", 1), [(0.0, 0)])
        self.assertEqual((self.scenes["sofa"]["watchers"], self.scenes["sofa"]["idle"]), (2, 2))

    def test_joining_takes_a_moment_of_dancing(self):
        for scene in ("joins", "legs"):   # with the arms, or with the legs alone
            with self.subTest(scene=scene):
                (t0, first), (t1, second) = self._numbers(scene, 1)
                self.assertEqual((first, second), (0, 2))
                self.assertGreaterEqual(t1 - t0, 1.5)
                self.assertLess(t1 - t0, 3.0)
                self.assertEqual(self._numbers(scene, 0), [(0.0, 1)], "player 1 is not disturbed")

    def test_four_dancers_get_four_numbers(self):
        last = {who: n for _t, who, n in self.scenes["four"]["changes"]}
        self.assertEqual(last, {0: 1, 1: 2, 2: 3, 3: 4})

    def test_who_was_there_first_but_never_moved_makes_room(self):
        self.assertEqual([n for _, n in self._numbers("sofa_first", 0)], [1, 0])
        self.assertEqual([n for _, n in self._numbers("sofa_first", 1)], [0, 1], "the dancer is player 1")

    def test_standing_still_for_15_s_while_others_dance(self):
        changes = self._numbers("rests", 1)
        self.assertEqual([n for _, n in changes], [0, 2, 0])
        self.assertTrue(25.0 <= changes[-1][0] <= 29.0, changes)   # danced until 10 s, 3 s window, 15 s

    def test_who_was_out_gets_their_own_number_back(self):
        for person in (0, 1):
            numbers = [n for _, n in self._numbers("both_rest", person)]
            self.assertEqual(numbers[-3:], [person + 1, 0, person + 1], "the second one starts again first")

    def test_a_lost_player_keeps_their_number(self):
        self.assertEqual(self._numbers("returns", 1)[-2:], [(10.0, -1), (11.5, 2)], "found again beside where they were lost")
        self.assertEqual(self._numbers("recognised", 0)[-2:], [(10.0, -1), (15.0, 1)], "recognised 5 s later, elsewhere")

    def test_a_stranger_waits_for_the_place_of_a_lost_player(self):
        changes = self._numbers("stranger", 2)
        self.assertEqual([n for _, n in changes], [0, 1])
        self.assertTrue(13.0 <= changes[-1][0] <= 13.5, changes)   # player 1 left at 10 s: 3 s

    def test_a_break_in_a_menu_puts_nobody_out(self):
        self.assertEqual([n for _, n in self._numbers("after_a_break", 1)], [0, 2], "20 s of rest, 6 of them while the other dances")
        self.assertEqual([n for _, n in self._numbers("video_hole", 1)], [0, 2], "20 s without video")

    def test_who_was_taken_for_a_lost_player_gives_the_number_back(self):
        self.assertEqual(self._numbers("taken_for_them", 1)[-2:], [(10.0, -1), (15.0, 2)], "recognised elsewhere in the picture")
        other = self._numbers("taken_for_them", 2)
        self.assertEqual(other[:2], [(10.5, 2), (15.0, 0)], "stood where player 2 was lost")
        self.assertEqual(other[-1][1], 3, "goes on as the next one")

    def test_who_only_stands_there_gives_the_place_back(self):
        self.assertEqual(self._numbers("given_back", 0), [(0.0, 1), (10.0, -1), (14.0, 1)])
        self.assertEqual(self._numbers("given_back", 1), [(12.0, 1), (14.0, 0)])

    def test_somebody_else_does_not_inherit_a_place(self):
        self.assertEqual(self._numbers("beside", 1), [(5.0, 0)], "stood there while the player was still in view")
        self.assertEqual(self._numbers("somebody_else", 2), [(10.5, 0)], "the tracker says it is not them")
        self.assertEqual(self._numbers("in_front", 1), [(8.0, 0), (13.0, -1)], "walks past in front of the player")
        self.assertEqual(self._numbers("in_front", 0), [(0.0, 1), (10.0, -1), (11.2, 1)])

    def test_who_hides_the_only_player_does_not_take_over(self):
        self.assertEqual(self._numbers("hides_the_player", 1), [(10.2, 0), (15.0, -1)], "twice as large: not the player")
        self.assertEqual(self._numbers("hides_the_player", 0), [(0.0, 1), (10.0, -1), (14.0, 1)])
        self.assertEqual(self._numbers("hides_for_long", 0), [(0.0, 1), (10.0, -1), (18.0, 1)], "the player gets the number back")
        self.assertEqual([n for _, n in self._numbers("hides_for_long", 1)], [0, 1, 0, -1])

    def test_moves_that_repeat_with_every_sample_count(self):
        (_, first), (t, second) = self._numbers("on_the_beat", 1)
        self.assertEqual((first, second), (0, 2))
        self.assertLessEqual(t, 6.5, "arms up and down again within 0.4 s")

    def test_walking_is_not_dancing(self):
        self.assertEqual(self._numbers("walks_in", 1), [(5.0, 0)], "walks in, stops and looks")
        (_, first), (t, second) = self._numbers("turns", 1)
        self.assertEqual((first, second), (0, 2))
        self.assertLessEqual(t, 8.0, "turns on the spot: not walking")

    def test_steps_from_side_to_side_are_dancing(self):
        for i in range(4):
            with self.subTest(i=i):
                (_, first), (t, second) = self._numbers(f"side_steps_{i}", 1)
                self.assertEqual((first, second), (0, 2))
                self.assertLessEqual(t, 5.5)

    def test_strolling_past_squatting_or_shaky_feet_are_not(self):
        self.assertEqual([n for _, n in self._numbers("strolls", 1)], [0, -1])
        for scene in ("squats", "shaky_30", "shaky_60"):
            with self.subTest(scene=scene):
                self.assertEqual(self._numbers(scene, 1), [(0.0, 0)])
        changes = self._numbers("rests_shaky", 1)
        self.assertEqual([n for _, n in changes], [0, 2, 0], "shaky feet do not keep a resting player in")
        self.assertLessEqual(changes[-1][0], 30.0)

    def test_two_who_start_together_both_play(self):
        self.assertEqual(self._numbers("starts_late", 0), [(0.0, 1)])
        (_, first), (t, second) = self._numbers("starts_late", 1)
        self.assertEqual((first, second), (0, 2))
        self.assertLessEqual(t, 3.5)

    def test_mirror_images_and_passers_by_stay_out(self):
        self.assertEqual(self._numbers("mirror", 1), [(0.0, 0)], "dances 1.5 m behind the player")
        self.assertEqual(self._numbers("walks_by", 1), [(1.0, 0)])

    def test_bodies_and_silhouettes_go_by_player(self):
        self.assertEqual(self.scenes["renumber"], {"players": 3, "ids": [9, 8, 0, 0], "mask": [0, 2, 1, 0]})


@unittest.skipUnless(os.name == "nt", "Native Windows runtime tests only run on Windows")
class TestFourDancers(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cli = _build_parity_cli()

    def test_two_runs_a_frame_are_enough_for_four(self):
        """Everybody is in every frame, whoever waits for their turn goes on moving, and nobody changes slot."""
        res = _run_feed(self.cli, "--test-shared-runs", [0])
        for scene, runs, turns in (("everybody", 4, 1.0), ("two_runs", 2, 0.5), ("close", 2, 0.5)):
            with self.subTest(scene=scene):
                r = res[scene]
                self.assertEqual((r["most"], r["fewest"]), (runs, runs))
                self.assertEqual(r["all"], r["frames"], "somebody was missing from a frame")
                self.assertEqual(r["seen"], [round(turns * r["frames"])] * 4)
                self.assertEqual(r["moved_ids"], 0)
                self.assertLess(r["off"], 0.01)
                self.assertTrue(0 <= r["full_at"] <= 90, r)   # `close`: 0.17 of the picture between neighbours
        r = res["stalls"]   # no video for 0.45 s and for 1.5 s: everybody is still there, where they were
        self.assertEqual((r["all"], r["moved_ids"]), (r["frames"], 0), r)
        self.assertLess(r["off"], 0.01)
        two = res["two_watch"]
        self.assertEqual(two["all"], two["frames"])
        self.assertEqual(two["seen"][:2], [two["frames"]] * 2, "the dancers do not wait for those who watch")
        for n in two["seen"][2:]:
            self.assertAlmostEqual(n, two["frames"] / 4, delta=2)
        before, after = res["idle_watcher"]
        self.assertEqual(after[:3], before[:3])
        self.assertGreater(after[3], before[3], "somebody new takes the slot of who never moves")
        self.assertEqual(res["busy_watcher"][0], res["busy_watcher"][1])
        before, after, returned = res["lost_behind"]
        self.assertEqual(after, before, "lost behind another dancer: back in the same slot")
        self.assertEqual(returned, 1 << before)
        dancer, sofa, returned, other, bodies = res["behind"]
        self.assertEqual(dancer[0], dancer[1], "the dancer's slot waited for them, also when they come back sideways")
        self.assertEqual(bodies, 3, "a stranger that narrow is not taken for a person")
        self.assertEqual((returned, other), (1 << dancer[0], 1 << sofa[1]), "who sat behind them is not them")
        dancer, hidden, returned, other, _ = res["hidden"]
        self.assertEqual((dancer[0], hidden[0]), (dancer[1], hidden[1]), "came out where the other one stood")
        self.assertEqual((returned, other), (1 << dancer[0] | 1 << hidden[0], 0))
        dancer, passer, returned, other, bodies = res["in_front"]
        self.assertEqual(dancer[0], dancer[1], "the crop of who walked past slid onto them")
        self.assertEqual((returned, other), (1 << dancer[0] | 1 << passer[0], 0), "both are recognised when they are seen again")
        self.assertEqual(bodies, 2)
        dancer, _, returned, _, bodies = res["nearer"]
        self.assertEqual(dancer[0], dancer[1], "somebody in the same clothes walked past, half as large again")
        self.assertEqual((returned, bodies), (1 << dancer[0], 2))
        self.assertEqual(res["first_look"], 0, "a wrong first pose does not lock the dancer out")
        self.assertEqual(res["change_sides"], 0, "who is in front keeps their number while the other one is hidden")
        self.assertEqual(res["stops_in_front"], 0, "in the same clothes only the size tells whose pose is left")
        followed, known = res["half_covered"]
        self.assertGreaterEqual(followed, 0)
        self.assertTrue(0 < known <= 30, "recognised once their own clothes can be seen")
        early, after = res["comes_in_sideways"]
        self.assertEqual(early, -1, "a stranger that narrow is not taken for a person")
        self.assertTrue(0 <= after <= 12, f"turned to the camera, found {after} frames later")
        self.assertTrue(0 < res["shown_in_turns"] <= 60, "the detector shows now one and now another")

    def test_hidden_bodies_leave_no_trace(self):
        res = _run_feed(self.cli, "--test-hide-bodies", [0])
        self.assertGreater(res["untouched"]["left_of_red"], 1.0)
        self.assertLess(res["apart"]["left_of_red"], 0.01, "the wall goes on where the person was")
        self.assertLess(res["side_by_side"]["left_of_red"], 0.35)
        for scene, r in res.items():
            self.assertEqual(r["blue_changed"], 0, f"{scene}: the one it is for stays as they are")

    def test_a_waiting_dancer_does_not_take_the_neighbours_pose(self):
        res = _run_feed(self.cli, "--test-waiting-match", [0])
        self.assertEqual(res["own"][1], 1)
        self.assertEqual(res["slid"][1], 1)
        self.assertEqual(res["empty"], 1, "the memory of an empty slot does not take the pose of who is followed")
        three, two, touching = res["learnt"]
        self.assertGreaterEqual(three, 25, "in a row of three each look is learnt")
        self.assertLessEqual(two, 1, "two dancers: as in Python")
        self.assertLessEqual(touching, 1)


@unittest.skipUnless(os.name == "nt", "Native Windows runtime tests only run on Windows")
class TestServicePlayers(unittest.TestCase):
    """LPSCamService.exe with its synthetic people, who stand still."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.native_dir = _ensure_native_built()

    def test_people_who_stand_still_are_not_sent_to_the_game(self):
        with _SyntheticService(self.native_dir, ["--test-synthetic-bodies=3"], extra_env={"LPSCAM_PLAYER_GATE": "1"}) as svc:
            svc.frames(3.0, until=lambda bf: bf["flags"] & 0x700 == 0x200)
            frames = svc.frames(1.0)
        self.assertGreater(len(frames), 10)
        for bf, mask in frames:
            self.assertEqual(bf["tracked_mask"], 1)
            self.assertEqual([b["slot"] for b in bf["bodies"]], [0])
            self.assertEqual(bf["watching"], 2, "two more only watching")
            if mask is not None:
                self.assertLessEqual(int(mask.max()), 1)
        self.assertIn("players: whoever dances", svc.stderr)
        self.assertIn("player 1 joins", svc.stderr)
        self.assertNotIn("player 2", svc.stderr)


if __name__ == "__main__":
    unittest.main()

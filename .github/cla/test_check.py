import unittest
from unittest.mock import patch

from check import LINE, OWNER, covered, participants, prior


def user(uid):
    return {"databaseId": uid, "login": f"user{uid}"}


class Check(unittest.TestCase):
    def setUp(self):
        self.pr = {"author": user(1), "editor": None, "body": LINE, "commits": {"totalCount": 1}}
        self.commit = {"authors": {"nodes": [{"user": user(2)}, {"user": user(3)}],
                                   "totalCount": 2}}

    def test_owner(self):
        self.assertTrue(covered(OWNER, {}, [], "v1"))

    def test_edited(self):
        self.assertTrue(covered(1, self.pr, [], "v1"))
        self.pr["body"] = "> " + LINE
        self.assertFalse(covered(1, self.pr, [], "v1"))

    def test_editor(self):
        self.pr["editor"] = user(2)
        self.assertFalse(covered(1, self.pr, [], "v1"))

    def test_mixed(self):
        self.pr["author"] = user(OWNER)
        self.assertEqual(set(participants(self.pr, [self.commit])), {OWNER, 2, 3})
        self.assertFalse(covered(2, self.pr, [], "v1"))

    def test_unlinked(self):
        self.commit["authors"]["nodes"][0]["user"] = None
        with self.assertRaises(ValueError):
            participants(self.pr, [self.commit])

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            participants(self.pr, [])
        self.commit["authors"]["totalCount"] = 5
        with self.assertRaises(ValueError):
            participants(self.pr, [self.commit])

    def test_record(self):
        records = [{"user_id": 2, "cla_blob": "v1"}]
        self.assertTrue(covered(2, self.pr, records, "v1"))
        self.assertFalse(covered(2, self.pr, records, "v2"))

    @patch("check.api")
    def test_prior(self, api):
        self.pr["baseRefOid"] = "abc"
        for blob in ("v1", "v2"):
            api.side_effect = [
                {"items": [{"user": {"id": 1}, "body": LINE, "number": 45}]},
                {"data": {"repository": {"pullRequest": self.pr}}},
                {"sha": "v1"},
            ]
            self.assertEqual(prior("eullm/forge", 1, "Alice", blob), blob == "v1")

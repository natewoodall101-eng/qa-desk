"""Build classroom fixtures locally and verify duplicate processing with FFmpeg."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import duplicate


def ffmpeg(*arguments):
    return subprocess.check_output(["ffmpeg", "-nostdin", "-v", "error", *map(str, arguments)])


def build_fixtures(folder):
    reference = folder / "reference.mp4"
    ordinary = folder / "ordinary.mov"
    synthetic = folder / "synthetic.mp4"
    software = folder / "different-encoder.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=size=160x120:rate=12",
           "-f", "lavfi", "-i", "sine=frequency=440", "-t", "1",
           "-c:v", "libx264", "-c:a", "aac", reference)
    ffmpeg("-i", reference, "-map", "0", "-c", "copy",
           "-metadata", "location=+37.1234-122.1234/", ordinary)
    tags = []
    for key, value in duplicate.SCHOOL_FIELDS.items():
        tags.extend(("-metadata", f"{key}={value.decode('ascii')}"))
    ffmpeg("-i", reference, "-map", "0", "-c", "copy", "-movflags", "use_metadata_tags",
           *tags, synthetic)
    ffmpeg("-i", reference, "-map", "0", "-c:v", "mpeg4", "-c:a", "copy",
           "-metadata", "software=QA Desk classroom fixture",
           "-movflags", "use_metadata_tags", software)


def media_hash(path, format):
    options = ["-c", "copy"] if format == "streamhash" else []
    return ffmpeg("-i", path, "-map", "0:v", "-map", "0:a?", *options,
                  "-f", format, "-hash", "sha256", "-")


class DuplicateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.folder = Path(cls.temp.name)
        build_fixtures(cls.folder)

    def duplicate(self, name):
        original = self.folder / name
        output = self.folder / f"copy-{name}"
        frozen = original.read_bytes()
        scan, _ = duplicate.scan(original)
        result = duplicate.create(original, output, scan["sha256"])
        self.assertEqual(original.read_bytes(), frozen)
        self.assertTrue(result["playback_verified"])
        self.assertFalse(result["container_changed"])
        self.assertEqual(media_hash(original, "streamhash"), media_hash(output, "streamhash"))
        self.assertEqual(media_hash(original, "framehash"), media_hash(output, "framehash"))
        return result, output

    def test_classroom_fields(self):
        result, output = self.duplicate("synthetic.mp4")
        self.assertEqual({key for _, key, _ in result["removed"]}, set(duplicate.SCHOOL_FIELDS))
        for key, value in duplicate.SCHOOL_FIELDS.items():
            self.assertNotIn(key.encode(), output.read_bytes())
            self.assertNotIn(value, output.read_bytes())

    def test_ordinary_location(self):
        result, _ = self.duplicate("ordinary.mov")
        self.assertEqual({key for _, key, _ in result["removed"]}, {"©xyz"})

    def test_reference_and_encoder(self):
        for name in ("reference.mp4", "different-encoder.mp4"):
            result, _ = self.duplicate(name)
            self.assertTrue(result["exact_copy"])
        self.assertEqual(result["source"]["technical"]["streams"][0]["codec_name"], "mpeg4")

    def test_external_origin_claim_is_preserved(self):
        origin = self.folder / "third-party-indicator.mp4"
        ffmpeg("-i", self.folder / "synthetic.mp4", "-map", "0", "-c", "copy",
               "-movflags", "use_metadata_tags", "-metadata", "aigc=third-party disclosure", origin)
        result, _ = self.duplicate(origin.name)
        self.assertTrue(result["exact_copy"])
        self.assertTrue(result["source"]["labels"])

    def test_signed_sample(self):
        sample = os.environ.get("QA_DESK_SIGNED_SAMPLE")
        if not sample:
            self.skipTest("Set QA_DESK_SIGNED_SAMPLE to an MP4 with embedded C2PA credentials")
        original = Path(sample)
        output = self.folder / "signed-copy.mp4"
        source, _ = duplicate.scan(original)
        self.assertTrue(source["c2pa"]["manifest"])
        result = duplicate.create(original, output, source["sha256"])
        self.assertEqual(result["source"]["c2pa"], result["duplicate"]["c2pa"])
        self.assertEqual(original.read_bytes(), output.read_bytes())

    def test_invalid_sources_and_existing_destination(self):
        file = self.folder / "invalid.mp4"
        file.write_bytes(b"invalid content")
        with self.assertRaisesRegex(ValueError, "supported MP4 or MOV"):
            duplicate.scan(file)
        file.write_bytes((self.folder / "reference.mp4").read_bytes()[:-20])
        with self.assertRaisesRegex(ValueError, "damaged or truncated"):
            duplicate.scan(file)
        reference = self.folder / "reference.mp4"
        with self.assertRaises(FileExistsError):
            duplicate.create(reference, reference, duplicate.digest(reference))
        output = self.folder / "invalid-copy.mp4"
        with self.assertRaisesRegex(ValueError, "differs from the scanned source"):
            duplicate.create(reference, output, "0" * 64)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

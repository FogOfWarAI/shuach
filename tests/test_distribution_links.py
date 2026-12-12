# SPDX-License-Identifier: Apache-2.0

import unittest

from scripts.inspect_distribution import check_documentation_links


class DistributionLinksTests(unittest.TestCase):
    def test_checks_links_and_images_but_skips_code(self):
        document = """\
```python
self.tables[2](role_ids)
```

~~~text
[example](missing.md)
~~~

Compare `self.tables[2](role_ids)` with [the guide](api.md#rating).
![diagram](../assets/model%20diagram.svg)
See the [guide][api] or [external docs](https://example.org).

[api]: api.md
"""
        files = {
            "docs/guide.md": document.encode(),
            "docs/api.md": b"",
            "assets/model diagram.svg": b"",
        }
        self.assertEqual(check_documentation_links(files), 3)

    def test_missing_files_and_paths_outside_the_archive_fail(self):
        for markup, error in [
            ("[guide](missing.md)", "Broken packaged documentation link"),
            ("![figure](missing.svg)", "Broken packaged documentation link"),
            ("[guide](../../private.md)", "Escaping documentation link"),
        ]:
            with self.subTest(markup=markup), self.assertRaisesRegex(ValueError, error):
                check_documentation_links({"docs/guide.md": markup.encode()})

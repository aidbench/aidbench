"""A module whose own import fails."""

import not_installed_anywhere  # noqa: F401  # ty: ignore[import-not-found]

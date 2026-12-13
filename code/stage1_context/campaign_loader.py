"""Sample-dataset-only campaign selector and bundle preparer for Stage 1."""

from __future__ import annotations

from pathlib import Path

from campaign_prep import CampaignDataBundle, DatasetIntegrityError, DatasetReader

from .models import SAMPLE_REQUESTS_FILENAME


def create_sample_dataset_reader(
    dataset_dir: Path | str = Path("dataset"),
) -> DatasetReader:
    """Create a read-only DatasetReader strictly bound to sample_marketing_requests.csv."""
    return DatasetReader(
        dataset_dir,
        requests_filename=SAMPLE_REQUESTS_FILENAME,
    )


class SampleCampaignPreparer:
    """Prepares single-campaign data bundles exclusively from the sample request dataset."""

    def __init__(self, dataset_dir: Path | str = Path("dataset")) -> None:
        self.dataset_dir: Path = Path(dataset_dir)
        self._reader: DatasetReader = create_sample_dataset_reader(self.dataset_dir)

    @property
    def reader(self) -> DatasetReader:
        """Return the underlying sample-dataset DatasetReader."""
        return self._reader

    def list_campaign_ids(self) -> tuple[str, ...]:
        """Return naturally sorted campaign IDs present in sample_marketing_requests.csv."""
        return self._reader.list_campaign_ids()

    def select_first_campaign_id(self) -> str:
        """Return the first naturally sorted campaign ID in sample_marketing_requests.csv."""
        campaign_ids = self.list_campaign_ids()
        if not campaign_ids:
            raise DatasetIntegrityError(
                f"No campaigns found in '{self.dataset_dir / SAMPLE_REQUESTS_FILENAME}'."
            )
        return campaign_ids[0]

    def prepare_first_campaign(self) -> CampaignDataBundle:
        """Prepare the complete deterministic data bundle for the first sample campaign."""
        first_campaign_id = self.select_first_campaign_id()
        return self.prepare_campaign(first_campaign_id)

    def prepare_campaign(self, campaign_id: str) -> CampaignDataBundle:
        """Prepare the complete deterministic data bundle for a specific sample campaign."""
        return self._reader.prepare_campaign(campaign_id)


__all__ = [
    "create_sample_dataset_reader",
    "SampleCampaignPreparer",
]

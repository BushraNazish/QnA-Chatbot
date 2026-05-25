"""
gcs_storage_provider.py

Google Cloud Storage implementation of StorageProvider.
Uploads raw file bytes to the configured GCS bucket and returns the gs:// URI.

Required env vars:
  GCS_BUCKET_NAME — target GCS bucket (must already exist)
"""

import os
from typing import BinaryIO
from google.cloud import storage
from src.interfaces.storage import StorageProvider


class GCSStorageProvider(StorageProvider):
    def __init__(self):
        bucket_name = os.getenv("GCS_BUCKET_NAME")
        if not bucket_name:
            raise EnvironmentError(
                "GCS_BUCKET_NAME is not set. Add it to your .env file before starting the server."
            )
        self.client = storage.Client()
        self.bucket = self.client.bucket(bucket_name)
        self.bucket_name = bucket_name

    def upload_file(self, file_name: str, file_stream: BinaryIO) -> str:
        """
        Uploads file_stream to GCS under file_name.
        Returns the gs:// URI of the uploaded object.
        Files are stored with a document_id prefix to prevent name collisions:
            {document_id}_{original_filename}
        """
        blob = self.bucket.blob(file_name)
        blob.upload_from_file(file_stream, rewind=True)
        return f"gs://{self.bucket_name}/{file_name}"

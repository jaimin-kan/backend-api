"""
Azure Blob Storage helper for PrintMatch API.

Handles downloading input files (SVS, GeoJSON) from Azure Blob Storage
to local temp storage, and uploading result files back after processing.

Requires: pip install azure-storage-blob azure-servicebus
Environment variables:
    AZURE_STORAGE_CONNECTION_STRING  - Blob Storage connection string
    AZURE_SERVICEBUS_CONNECTION_STRING - Service Bus connection string
    AZURE_SERVICEBUS_QUEUE_NAME - Service Bus queue name (default: printmatch-jobs)
    AZURE_INPUT_CONTAINER - Input blob container name (default: slides)
    AZURE_OUTPUT_CONTAINER - Output blob container name (default: results)
"""

import os
import json
import shutil
import tempfile
from loguru import logger

from azure.storage.blob import BlobServiceClient
from azure.servicebus import ServiceBusClient, ServiceBusReceiveMode

# Configuration from environment
STORAGE_CONN_STR = os.environ.get("AZURE_STORAGE_CONNECTION_STRING", "")
SERVICEBUS_CONN_STR = os.environ.get("AZURE_SERVICEBUS_CONNECTION_STRING", "")
QUEUE_NAME = os.environ.get("AZURE_SERVICEBUS_QUEUE_NAME", "printmatch-jobs")
INPUT_CONTAINER = os.environ.get("AZURE_INPUT_CONTAINER", "slides")
OUTPUT_CONTAINER = os.environ.get("AZURE_OUTPUT_CONTAINER", "results")

CHUNK_SIZE = 8 * 1024 * 1024  # 8 MB download chunks


class BlobHelper:
    def __init__(self):
        self.blob_service = BlobServiceClient.from_connection_string(STORAGE_CONN_STR)
        self.input_container = self.blob_service.get_container_client(INPUT_CONTAINER)
        self.output_container = self.blob_service.get_container_client(OUTPUT_CONTAINER)
        logger.info(f"BlobHelper initialized | input={INPUT_CONTAINER} output={OUTPUT_CONTAINER}")

    def download_blob_to_temp(self, blob_path, temp_dir):
        """Download a blob to local temp directory, streaming in chunks.

        Args:
            blob_path: Path within the input container (e.g. 'Batch_001/HE/RefScan.svs')
            temp_dir: Local temp directory to save to

        Returns:
            Local file path where the blob was saved
        """
        local_path = os.path.join(temp_dir, blob_path.replace("/", os.sep))
        os.makedirs(os.path.dirname(local_path), exist_ok=True)

        blob_client = self.input_container.get_blob_client(blob_path)
        blob_props = blob_client.get_blob_properties()
        file_size = blob_props.size
        logger.info(f"Downloading blob: {blob_path} ({file_size / (1024*1024):.1f} MB)")

        downloaded = 0
        stream = blob_client.download_blob()
        with open(local_path, "wb") as f:
            for chunk in stream.chunks():
                f.write(chunk)
                downloaded += len(chunk)
                if file_size > 100 * 1024 * 1024:  # Log progress for files > 100MB
                    pct = (downloaded / file_size) * 100
                    logger.debug(f"  {blob_path}: {pct:.0f}% ({downloaded / (1024*1024):.0f} MB)")

        logger.info(f"Downloaded: {blob_path} → {local_path}")
        return local_path

    def download_batch_files(self, batch_data):
        """Download all files referenced in a batch to a temp directory.

        Args:
            batch_data: Dict with 'batch_id' and 'batch' list containing
                        annotation_img, json, target_imgs blob paths

        Returns:
            (temp_dir, batch_data_with_local_paths)
        """
        temp_dir = tempfile.mkdtemp(prefix=f"pm_{batch_data['batch_id']}_")
        logger.info(f"Temp directory for batch {batch_data['batch_id']}: {temp_dir}")

        for item in batch_data["batch"]:
            # Download annotation slide (HE)
            if item.get("annotation_img"):
                item["annotation_img"] = self.download_blob_to_temp(
                    item["annotation_img"], temp_dir
                )

            # Download GeoJSON annotation file
            if item.get("json"):
                item["json"] = self.download_blob_to_temp(
                    item["json"], temp_dir
                )

            # Download target slides (5x, etc.)
            if item.get("target_imgs"):
                local_targets = []
                for blob_path in item["target_imgs"]:
                    local_path = self.download_blob_to_temp(blob_path, temp_dir)
                    local_targets.append(local_path)
                item["target_imgs"] = local_targets

        return temp_dir, batch_data

    def upload_results(self, batch_id, res_dir):
        """Upload all result files from res/{batch_id}/ to the output blob container.

        Args:
            batch_id: The batch ID
            res_dir: Local results directory (e.g. 'res/238/')

        Returns:
            List of uploaded blob paths
        """
        uploaded = []

        if not os.path.exists(res_dir):
            logger.warning(f"Results directory does not exist: {res_dir}")
            return uploaded

        for root, dirs, files in os.walk(res_dir):
            for file_name in files:
                local_path = os.path.join(root, file_name)
                # Blob path: {batch_id}/filename.png
                relative = os.path.relpath(local_path, res_dir)
                blob_path = f"{batch_id}/{relative}".replace("\\", "/")

                blob_client = self.output_container.get_blob_client(blob_path)
                file_size = os.path.getsize(local_path)
                logger.info(f"Uploading: {local_path} → {blob_path} ({file_size / (1024*1024):.1f} MB)")

                with open(local_path, "rb") as f:
                    blob_client.upload_blob(f, overwrite=True, max_concurrency=4)

                uploaded.append(blob_path)
                logger.info(f"Uploaded: {blob_path}")

        return uploaded

    def cleanup_temp(self, temp_dir):
        """Remove temporary directory and all its contents."""
        if temp_dir and os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)
            logger.info(f"Cleaned up temp directory: {temp_dir}")


class ServiceBusListener:
    """Listens to Azure Service Bus queue for new batch processing jobs."""

    def __init__(self, blob_helper):
        self.blob_helper = blob_helper
        self.sb_client = ServiceBusClient.from_connection_string(SERVICEBUS_CONN_STR)
        self.receiver = self.sb_client.get_queue_receiver(
            queue_name=QUEUE_NAME,
            receive_mode=ServiceBusReceiveMode.PEEK_LOCK,
        )
        logger.info(f"ServiceBusListener initialized | queue={QUEUE_NAME}")

    def process_message(self, message):
        """Process a single Service Bus message.

        Expected message body (JSON):
        {
            "batch_id": "238",
            "batch": [
                {
                    "id": "47441",
                    "annotation_img": "Batch_001/HE/RefScan.svs",
                    "json": "Batch_001/Json/annotations.geojson",
                    "target_imgs": ["Batch_001/5x/TargetScan.svs"],
                    "layers": "."
                }
            ]
        }
        """
        import pandas as pd
        from send_to_match import match
        import consts_and_errors as cae

        body = json.loads(str(message))
        batch_id = body["batch_id"]
        logger.info(f"Received Service Bus message for batch: {batch_id}")

        temp_dir = None
        try:
            # Step 1: Download all blobs to temp
            temp_dir, batch_data = self.blob_helper.download_batch_files(body)
            logger.info(f"All files downloaded for batch {batch_id}")

            # Step 2: Build DataFrame (same format as HTTP /match endpoint)
            df = pd.DataFrame(batch_data["batch"])

            # Step 3: Process using existing pipeline — no changes needed
            df, status = match(df, batch_id)
            logger.info(f"Batch {batch_id} processing complete: {status}")

            # Step 4: Upload results to blob storage
            res_dir = f"{cae.RES_PATH}{batch_id}"
            uploaded = self.blob_helper.upload_results(batch_id, res_dir)
            logger.info(f"Uploaded {len(uploaded)} result files for batch {batch_id}")

            # Step 5: Clean up local files
            self.blob_helper.cleanup_temp(temp_dir)
            shutil.rmtree(res_dir, ignore_errors=True)

            return status

        except Exception as e:
            logger.error(f"Failed to process batch {batch_id}: {e}")
            if temp_dir:
                self.blob_helper.cleanup_temp(temp_dir)
            raise

    def listen(self):
        """Main loop — listens to Service Bus and processes messages."""
        logger.info("Service Bus listener started, waiting for messages...")

        while True:
            try:
                messages = self.receiver.receive_messages(
                    max_message_count=1,
                    max_wait_time=5,  # seconds — poll every 5s like current worker
                )

                if not messages:
                    continue

                for message in messages:
                    try:
                        self.process_message(message)
                        self.receiver.complete_message(message)
                        logger.info("Message acknowledged on Service Bus")
                    except Exception as e:
                        logger.error(f"Message processing failed: {e}")
                        # Message will return to queue after lock timeout
                        # for retry by another instance or later attempt

            except Exception as e:
                logger.error(f"Service Bus listener error: {e}")
                import time
                time.sleep(10)  # Back off on connection errors

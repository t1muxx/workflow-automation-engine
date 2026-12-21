import logging
import uuid

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.integrations.webhook import WebhookClient
from app.models import DeliveryLog, DeliveryStatus, ItemStatus
from app.repositories.delivery import DeliveryRepository
from app.repositories.item import ItemRepository, ResultRepository
from app.repositories.workflow import WorkflowRepository

logger = logging.getLogger(__name__)


class DeliveryService:
    """Фоновая доставка: открывает СВОЮ сессию, сессия HTTP-запроса к этому моменту закрыта."""

    def __init__(
        self, session_factory: async_sessionmaker[AsyncSession], webhook: WebhookClient
    ) -> None:
        self._session_factory = session_factory
        self._webhook = webhook

    async def deliver(self, item_id: uuid.UUID) -> None:
        async with self._session_factory() as session:
            items = ItemRepository(session)
            try:
                if not await items.claim_for_delivery(item_id):
                    await session.rollback()
                    return  # не approved или уже забрана другим воркером

                item = await items.get(item_id)
                workflow = await WorkflowRepository(session).get_by_id(item.workflow_id)
                result = await ResultRepository(session).latest_for_item(item_id)

                if not workflow.webhook_url or result is None or result.extracted_data is None:
                    item.status = ItemStatus.APPROVED.value
                    await session.commit()
                    logger.warning("delivery skipped: no target or data, item=%s", item_id)
                    return

                url = workflow.webhook_url
                payload = {
                    "item_id": str(item_id),
                    "workflow": workflow.slug,
                    "source": item.source,
                    "metadata": item.metadata_,
                    "original_text": item.raw_content,
                    "data": result.extracted_data,
                }
                headers = {**workflow.webhook_headers, "Idempotency-Key": str(item_id)}
                secret = workflow.webhook_secret
                await session.commit()  # claim зафиксирован, соединение свободно на время HTTP

                attempts = await self._webhook.deliver(
                    url, payload, secret=secret, headers=headers
                )

                deliveries = DeliveryRepository(session)
                for a in attempts:
                    await deliveries.add(
                        DeliveryLog(
                            item_id=item_id,
                            target_url=url,
                            attempt_no=a.attempt_no,
                            status=(DeliveryStatus.SUCCESS if a.success else DeliveryStatus.FAILED).value,
                            http_status=a.http_status,
                            response_body=a.response_body,
                            error=a.error,
                            duration_ms=a.duration_ms,
                        )
                    )
                ok = bool(attempts) and attempts[-1].success
                item.status = (ItemStatus.DELIVERED if ok else ItemStatus.FAILED).value
                await session.commit()
                logger.info("delivery finished item=%s ok=%s attempts=%d", item_id, ok, len(attempts))
            except Exception:
                logger.exception("delivery crashed item=%s", item_id)
                await session.rollback()
                await items.set_status(item_id, ItemStatus.FAILED)
                await session.commit()
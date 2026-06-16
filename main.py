from __future__ import annotations

from customer_service_ai.pipeline import CustomerSupportPipeline


def main() -> None:
    pipeline = CustomerSupportPipeline()
    pipeline.run()


if __name__ == "__main__":
    main()

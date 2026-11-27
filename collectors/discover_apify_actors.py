
import requests

SEARCH_URL = "https://api.apify.com/v2/store"

SEARCH_TERMS = [
    "LIHKG",
    "Futu Moomoo",
    "Naver Finance",
    "Daum Finance",
]


def search_actors(term):
    response = requests.get(
        SEARCH_URL,
        params={"search": term, "limit": 10},
        timeout=30,
    )
    response.raise_for_status()

    return response.json().get("data", {}).get("items", [])


def main():
    for term in SEARCH_TERMS:
        print("\n" + "=" * 65)
        print("SEARCH:", term)
        print("=" * 65)

        try:
            actors = search_actors(term)

            if not actors:
                print("No matching Actors found.")
                continue

            for actor in actors[:10]:
                pricing = actor.get("currentPricingInfo") or {}
                stats = actor.get("stats") or {}

                print("\nTitle:", actor.get("title"))
                print(
                    "Actor ID:",
                    f"{actor.get('username')}/{actor.get('name')}",
                )
                print("Pricing:", pricing.get("pricingModel", "Unknown"))
                print("Rating:", stats.get("actorReviewRating", "N/A"))
                print("Reviews:", stats.get("actorReviewCount", 0))
                print("Total users:", stats.get("totalUsers", 0))
                print("URL:", actor.get("url"))
                print("Notice:", actor.get("notice"))

        except requests.RequestException as exc:
            print("Search failed:", exc)


if __name__ == "__main__":
    main()

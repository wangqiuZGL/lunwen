# Round2 review outcome

Reviewer same agent `/root/refine_proposal28`, configured gpt-6-astra/xhigh, same-family provisional. Returned READY_FOR_DIAGNOSTIC_DATA_COLLECTION, score7.0/10; novelty not confirmed.

Supported next action is data collection for same frozen native backbone on unseen official-train images, with image-disjoint training/calibration/diagnostic groups. Do not launch ROI heads or full backbone training.

Critical equivalence: E[deltaAcc|x]=P(rescue|x)-P(harm|x)=P(B correct|x)-P(A correct|x). Three-class prediction is not a new decision principle by itself. Matched linear utility, two-unary difference, and three-class controls are mandatory, at least3 cheap head seeds.

Correct risk event is P(switch and B wrong | A correct, fixed rule unresolved). It is neither switched-sample error fraction nor global error rate. Repeated expressions from one image cannot be treated as independent Bernoulli samples. Preselect one expression per calibration image or use an explicit image-level event.

For4 threshold policies and overall95% confidence, a1% risk budget needs >=437 independent eligible calibration samples even if no harmful switch occurs. Thus budget/calibration feasibility must be checked against the number of unseen train images; cannot assert a guarantee from17 rescue cases.

Full innovation requires a new mechanism to exceed linear utility and unary difference on locked independent evaluation under comparable coverage and risk. Otherwise retain the engineering gain and explicitly conclude simple calibration suffices.

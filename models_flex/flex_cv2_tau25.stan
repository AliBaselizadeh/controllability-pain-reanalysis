// Generalisation of the published models prec_change_dyn.stan and mean_shift_dyn.stan
// (Habermann & Büchel, GIN 10.12751/g-node.1qbf71). Priors, the dynamic U prior and the
// alpha update are copied from those files. Three switches select the variant:
//   shared_cp = 1: C and P share per-intensity prior means (precision-change family)
//   shared_cp = 0: C and P have separate prior means (mean-shift family)
//   sigma_mode = 1: one rating SD for all conditions (as mean_shift_dyn.stan)
//   sigma_mode = 2: one SD for C and P, a separate SD for U
//   sigma_mode = 3: separate SDs for C, P and U (as prec_change_dyn.stan)
//   lik = 0: normal, untruncated (as published); 1: censored at 0 and 100; 2: truncated to [0,100]
data {
  int n_subs; int n_trials; int n_sessions; int n_ints; int n_conds;
  array[3] int mu_abs;
  array[n_sessions, n_trials, n_subs] int intensity;
  array[n_sessions, n_trials, n_subs] int condition;   // 1 = C, 2 = P, 3 = U
  array[n_sessions, n_trials, n_subs] real<lower=0, upper=100> rating;
  int<lower=0,upper=1> shared_cp;
  int<lower=1,upper=3> sigma_mode;
  int<lower=0,upper=2> lik;
  array[n_sessions, n_trials, n_subs] int<lower=0,upper=1> train;
  int<lower=0,upper=1> block_re;   // 1 = per-participant, per-session random offset added to every rating mean   // 1 = used for fitting (cross-validation)
}
transformed data {
  array[3, 3] int sig_ix = {{1,1,1},{1,1,2},{1,2,3}};   // [sigma_mode, condition] -> sigma index
  int n_mean_sets = shared_cp == 1 ? 2 : 3;            // U, C(/P), P
  int n_sig = sigma_mode;                              // number of SD parameters used
}
parameters {
  real h_mean; real<lower=0> h_sd;
  array[3] real mean_priors_mean; real mean_priors_sd_log;
  array[n_ints, n_mean_sets, n_subs] real means_prior;    // [,1,] U; [,2,] C (and P if shared); [,3,] P if not shared
  array[n_sig, n_subs] real sigma_log;
  vector[n_subs] h_raw;
  vector<lower=0,upper=1>[n_subs] alpha;
  array[block_re] real<lower=0> tau_b;
  array[block_re ? n_sessions : 0, n_subs] real b_raw;
}
transformed parameters {
  real mean_priors_sd = exp(mean_priors_sd_log);
  vector[n_subs] h = h_mean + h_sd * h_raw;
}
model {
  h_mean ~ std_normal(); h_sd ~ std_normal(); h_raw ~ std_normal();
  alpha ~ normal(0.5, 0.3);
  if (block_re == 1) { tau_b[1] ~ normal(0, 25); for (k in 1:n_sessions) b_raw[k] ~ std_normal(); }
  mean_priors_mean[1] ~ normal(30,10); mean_priors_mean[2] ~ normal(50,10); mean_priors_mean[3] ~ normal(70,10);
  mean_priors_sd_log ~ normal(1.5,0.5);
  for (s in 1:n_subs) for (k in 1:n_mean_sets) for (j in 1:n_ints) means_prior[j,k,s] ~ normal(mean_priors_mean[j], mean_priors_sd);
  for (k in 1:n_sig) sigma_log[k] ~ normal(1.5,0.5);
  for (s in 1:n_subs) {
    vector[3] u_counter = [5,5,5]';
    for (sess in 1:n_sessions) for (t in 1:n_trials) {
      int c = condition[sess,t,s]; int i = intensity[sess,t,s];
      real mu; real sd_ = exp(sigma_log[sig_ix[sigma_mode, c], s]);
      if (c == 3) {
        vector[3] w = u_counter / sum(u_counter);
        real m_prior = dot_product(to_vector(means_prior[,1,s]), w);
        mu = m_prior + alpha[s] * ((mu_abs[i] - h[s]*t) - m_prior);
        u_counter[i] -= 1; if (sum(u_counter) == 0) u_counter = [5,5,5]';
      } else if (c == 1 || shared_cp == 1) mu = means_prior[i,2,s];
      else mu = means_prior[i,3,s];
      if (block_re == 1) mu += tau_b[1] * b_raw[sess, s];
      real y = rating[sess,t,s];
      if (train[sess,t,s] == 0) continue;
      if (lik == 0) target += normal_lpdf(y | mu, sd_);
      else if (lik == 1) {
        if (y <= 0) target += normal_lcdf(0 | mu, sd_);
        else if (y >= 100) target += normal_lccdf(100 | mu, sd_);
        else target += normal_lpdf(y | mu, sd_);
      } else target += normal_lpdf(y | mu, sd_) - log_diff_exp(normal_lcdf(100 | mu, sd_), normal_lcdf(0 | mu, sd_));
    }
  }
}
generated quantities {
  vector[n_subs*n_trials*n_sessions] log_lik;
  {
    int ix = 1;
    for (s in 1:n_subs) {
      vector[3] u_counter = [5,5,5]';
      for (sess in 1:n_sessions) for (t in 1:n_trials) {
        int c = condition[sess,t,s]; int i = intensity[sess,t,s];
        real mu; real sd_ = exp(sigma_log[sig_ix[sigma_mode, c], s]);
        if (c == 3) {
          vector[3] w = u_counter / sum(u_counter);
          real m_prior = dot_product(to_vector(means_prior[,1,s]), w);
          mu = m_prior + alpha[s] * ((mu_abs[i] - h[s]*t) - m_prior);
          u_counter[i] -= 1; if (sum(u_counter) == 0) u_counter = [5,5,5]';
        } else if (c == 1 || shared_cp == 1) mu = means_prior[i,2,s];
        else mu = means_prior[i,3,s];
        if (block_re == 1) mu += tau_b[1] * b_raw[sess, s];
      real y = rating[sess,t,s];
        if (lik == 0) log_lik[ix] = normal_lpdf(y | mu, sd_);
        else if (lik == 1) {
          if (y <= 0) log_lik[ix] = normal_lcdf(0 | mu, sd_);
          else if (y >= 100) log_lik[ix] = normal_lccdf(100 | mu, sd_);
          else log_lik[ix] = normal_lpdf(y | mu, sd_);
        } else log_lik[ix] = normal_lpdf(y | mu, sd_) - log_diff_exp(normal_lcdf(100 | mu, sd_), normal_lcdf(0 | mu, sd_));
        ix += 1;
      }
    }
  }
}

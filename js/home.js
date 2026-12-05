(function($) {
  "use strict"; // Start of use strict

  // Close the mobile menu when a link is clicked
  $('#mainNav .nav-link').click(function() {
    $('.navbar-collapse').collapse('hide');
  });

  // Highlight the current section in the navbar
  $('body').scrollspy({
    target: '#mainNav',
    offset: 80
  });

  // Append a LinkedIn-style duration ("1 year 6 months") to experience dates.
  // Months are counted inclusively; a missing data-end means "until today".
  function formatDuration(months) {
    var years = Math.floor(months / 12);
    var rest = months % 12;
    var parts = [];
    if (years) parts.push(years + (years > 1 ? ' years' : ' year'));
    if (rest) parts.push(rest + (rest > 1 ? ' months' : ' month'));
    return parts.join(' ');
  }
  $('#experience h5[data-start]').each(function() {
    var start = this.getAttribute('data-start').split('-').map(Number);
    var endAttr = this.getAttribute('data-end');
    var now = new Date();
    var end = endAttr ? endAttr.split('-').map(Number) : [now.getFullYear(), now.getMonth() + 1];
    var months = (end[0] - start[0]) * 12 + (end[1] - start[1]) + 1;
    if (months > 0) {
      $('<span class="duration"></span>').text(' · ' + formatDuration(months)).appendTo(this);
    }
  });

  // Show only the first projects by default
  var VISIBLE_PROJECTS = 6;
  var $projects = $('.project');
  $projects.slice(VISIBLE_PROJECTS).addClass('is-hidden');
  if ($projects.length <= VISIBLE_PROJECTS) {
    $('#show_more_projects').hide();
  }
  $('#show_more_projects').click(function() {
    $projects.removeClass('is-hidden');
    $(this).hide();
  });

  // Light / dark theme toggle (light by default, choice remembered)
  $('.theme-toggle').click(function() {
    var root = document.documentElement;
    var dark = root.getAttribute('data-theme') !== 'dark';
    if (dark) {
      root.setAttribute('data-theme', 'dark');
    } else {
      root.removeAttribute('data-theme');
    }
    try { localStorage.setItem('theme', dark ? 'dark' : 'light'); } catch (e) {}
  });

  // Footer year
  $('#year').text(new Date().getFullYear());

})(jQuery); // End of use strict
